"""Distribution-matching baselines with random frozen encoders (no augmentation)."""

import json
from typing import Callable

import torch
from torch import nn

from model.embedder_pool import EmbedderPool
from model.nets import get_net
from registry import register_method
from utils.profiling import nvtx_range

from .base import BaseDistiller
from .common import init_syn_from_real, real_batch_per_class


class RandomFeatureDistiller(BaseDistiller):
    """Match distributions under a newly sampled frozen encoder each step."""

    feature_loss: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]

    def __init__(self, args, dst_train, dst_test, device, dist_ctx=None):
        super().__init__(args, dst_train, dst_test, device, dist_ctx=dist_ctx)
        info = self.cfg["dataset_info"]
        self.channel = int(info["channel"])
        self.num_classes = int(info["num_classes"])
        self.im_size = tuple(info["im_size"])
        self.ipc = int(self.cfg["ipc"])
        self.dcfg = self.cfg["distill"]
        self.generator = torch.Generator().manual_seed(int(self.cfg.get("seed", 0)))
        self.loss_reduction = str(self.cfg.get("loss_reduction", "mean"))
        if self.loss_reduction not in {"mean", "sum"}:
            raise ValueError("loss_reduction must be 'mean' or 'sum'")

    def _new_network(self) -> nn.Module:
        net = get_net(
            self.cfg["model"], self.channel, self.num_classes, self.im_size
        ).to(self.device).eval()
        net.requires_grad_(False)
        return net

    def _distribution_loss(
        self,
        net: nn.Module,
        images: torch.Tensor,
        labels: torch.Tensor,
        real_by_class,
    ) -> torch.Tensor:
        # 真实/合成两路前向各合并为一次批量卷积，再在各类对应的特征切片上算
        # feature_loss。与逐类前向的唯一差异是卷积核在不同 batch 形状下的浮点
        # 重结合误差。
        real_batches: list[torch.Tensor] = []
        syn_batches: list[torch.Tensor] = []
        class_slices: list[tuple[int, int, int, int]] = []
        real_offset = 0
        syn_offset = 0
        for class_idx in range(self.num_classes):
            real = real_by_class[class_idx].to(self.device)
            synthetic = images[labels == class_idx]
            real_batches.append(real)
            syn_batches.append(synthetic)
            class_slices.append(
                (
                    real_offset,
                    real_offset + real.shape[0],
                    syn_offset,
                    syn_offset + synthetic.shape[0],
                )
            )
            real_offset += real.shape[0]
            syn_offset += synthetic.shape[0]
        real_features = EmbedderPool.forward_embed(net, torch.cat(real_batches)).detach()
        syn_features = EmbedderPool.forward_embed(net, torch.cat(syn_batches))
        total = images.new_zeros(())
        for real_start, real_end, syn_start, syn_end in class_slices:
            total = total + self.feature_loss(
                real_features[real_start:real_end],
                syn_features[syn_start:syn_end],
            )
        return total / self.num_classes if self.loss_reduction == "mean" else total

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
        history_losses: list[torch.Tensor] = []
        log_interval = int(self.dcfg["log_interval"])
        for iteration in range(1, int(self.dcfg["iterations"]) + 1):
            net = self._new_network()
            real_by_class = real_batch_per_class(
                self.dst_train,
                self.num_classes,
                int(self.dcfg["batch_real_per_class"]),
                generator=self.generator,
                device=self.device,
            )
            image_optimizer.zero_grad(set_to_none=True)
            with nvtx_range(f"{self.method_name}.loss"), self._autocast():
                loss = self._distribution_loss(net, images, labels, real_by_class)
            with nvtx_range(f"{self.method_name}.backward"):
                loss.backward()
            self._opt_step(image_optimizer)

            # 延迟物化：每 iter 只保留 detach 的标量，收尾一次性 D2H，
            # 不再每 iter 为 history 做一次 GPU→CPU 同步。
            history_losses.append(loss.detach())
            if self._is_main and (iteration == 1 or iteration % log_interval == 0):
                print(f"[{self.method_name} {iteration}/{self.dcfg['iterations']}] "
                      f"loss={float(loss.detach()):.4f}")

        loss_values = torch.stack(history_losses).cpu().tolist()
        history = [
            {"iter": iteration, "loss": value}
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


@register_method("dm", "distiller")
class DM(RandomFeatureDistiller):
    """Dataset Condensation with Distribution Matching."""

    @staticmethod
    def feature_loss(real: torch.Tensor, synthetic: torch.Tensor) -> torch.Tensor:
        return (real.mean(dim=0) - synthetic.mean(dim=0)).pow(2).sum()
