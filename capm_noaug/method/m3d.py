"""M3D: Dataset Condensation by Minimizing Maximum Mean Discrepancy (no augmentation).

Mirrors the official implementation (Hansong-Zhang/M3D) with every augmentation
and the IDC-style factor decoder removed: one frozen random encoder serves
``ipm`` consecutive iterations, each class takes its own optimizer step on the
multi-kernel MMD loss, and the stored synthetic class is the ipc images
directly.
"""

import json

import torch
from torch import nn

from model.embedder_pool import EmbedderPool
from registry import register_method
from utils.profiling import nvtx_range

from .common import (
    clamp_to_valid_range,
    init_syn_from_real,
    normalized_clamp_bounds,
    real_batch_per_class,
)
from .dm import RandomFeatureDistiller


def _multi_kernel_mmd(
    real: torch.Tensor,
    synthetic: torch.Tensor,
    scales: list[float],
) -> torch.Tensor:
    """Biased multi-kernel MMD with the official M3D RBF bandwidth heuristic."""
    joined = torch.cat((real.detach(), synthetic.detach()), dim=0)
    distances = torch.pdist(joined).square()
    # Official M3D (m3dloss.py) uses the mean of the off-diagonal pairwise
    # squared distances of the joint batch, which equals the mean over the
    # pdist entries.
    bandwidth = distances.mean().clamp_min(1e-6)

    def kernel(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        squared = torch.cdist(left, right).square()
        return sum(torch.exp(-squared / (bandwidth * scale)) for scale in scales)

    return (
        kernel(real, real).mean()
        + kernel(synthetic, synthetic).mean()
        - 2 * kernel(real, synthetic).mean()
    )


@register_method("m3d", "distiller")
class M3D(RandomFeatureDistiller):
    """Dataset Condensation by Minimizing Maximum Mean Discrepancy.

    One frozen random encoder serves ``ipm`` consecutive iterations and each
    class takes its own optimizer step; synthetic images are the learnable
    ipc images per class (no factor decoding, no augmentation).
    """

    def __init__(self, args, dst_train, dst_test, device, dist_ctx=None):
        super().__init__(args, dst_train, dst_test, device, dist_ctx=dist_ctx)
        self.ipm = int(self.cfg.get("ipm", 5))
        if self.ipm < 1:
            raise ValueError("M3D ipm 必须为正数")
        info = self.cfg["dataset_info"]
        self.image_min, self.image_max = normalized_clamp_bounds(
            info.get("mean"), info.get("std"), self.device
        )

    def feature_loss(self, real: torch.Tensor, synthetic: torch.Tensor) -> torch.Tensor:
        return _multi_kernel_mmd(
            real,
            synthetic,
            [float(scale) for scale in self.cfg.get("kernel_scales", [0.5, 1.0, 2.0])],
        )

    def distill(self):
        images, labels = init_syn_from_real(
            self.dst_train,
            self.num_classes,
            self.ipc,
            self.channel,
            self.im_size,
            generator=self.generator,
            init=str(self.cfg.get("init", "real")),
        )
        images = nn.Parameter(images.to(self.device))
        labels = labels.to(self.device)
        image_optimizer = torch.optim.SGD(
            [images],
            lr=float(self.dcfg["image_lr"]),
            momentum=float(self.cfg.get("image_momentum", 0.5)),
        )
        # DDP：初始化完成后按 rank 分流真实数据采样（rank0 保持原随机流）。
        self._shard_generator(self.generator)
        net = None
        history_losses: list[torch.Tensor] = []
        log_interval = int(self.dcfg["log_interval"])
        for iteration in range(1, int(self.dcfg["iterations"]) + 1):
            if net is None or (iteration - 1) % self.ipm == 0:
                net = self._new_network()
            real_by_class = real_batch_per_class(
                self.dst_train,
                self.num_classes,
                int(self.dcfg["batch_real_per_class"]),
                generator=self.generator,
                device=self.device,
            )
            # device 侧 float64 累加（fp32→fp64 精确、顺序不变），逐 class 的
            # float() 同步降为每 iter 零次（仅打印点同步一次）。
            loss_acc = torch.zeros((), dtype=torch.float64, device=self.device)
            for class_idx in range(self.num_classes):
                image_optimizer.zero_grad(set_to_none=True)
                with nvtx_range(f"{self.method_name}.loss"), self._autocast():
                    real = real_by_class[class_idx].to(self.device)
                    synthetic = images[labels == class_idx]
                    real_features = EmbedderPool.forward_embed(net, real).detach()
                    synthetic_features = EmbedderPool.forward_embed(net, synthetic)
                    loss = self.feature_loss(real_features, synthetic_features)
                with nvtx_range(f"{self.method_name}.backward"):
                    loss.backward()
                self._opt_step(image_optimizer)
                loss_acc += loss.detach()
            if self.image_min is not None and self.image_max is not None:
                with torch.no_grad():
                    images.copy_(
                        clamp_to_valid_range(images, self.image_min, self.image_max)
                    )

            history_losses.append(loss_acc)
            if self._is_main and (iteration == 1 or iteration % log_interval == 0):
                print(f"[{self.method_name} {iteration}/{self.dcfg['iterations']}] "
                      f"loss={float(loss_acc) / self.num_classes:.4f}")

        loss_values = torch.stack(history_losses).cpu().tolist()
        history = [
            {"iter": iteration, "loss": value / self.num_classes}
            for iteration, value in enumerate(loss_values, start=1)
        ]
        if self._is_main:
            with open(self.out_dir / "history.json", "w", encoding="utf-8") as file:
                json.dump(history, file, ensure_ascii=False, indent=1)
        return {
            "images": images.detach().cpu(),
            "labels": labels.detach().cpu(),
            "info": {
                "final_loss": history[-1]["loss"],
                "iterations": int(self.dcfg["iterations"]),
            },
        }
