"""DANCE: Dual-View Distribution Alignment for Dataset Condensation (no augmentation).

Keeps the official model-pool interval sampling and the dual-view loop; the
IDC-style multi-formation decoder, batch_syn_max subsampling, and every
augmentation are removed — each synthetic class is the ipc learnable images
directly.
"""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from model.embedder_pool import EmbedderPool
from model.nets import get_net
from registry import register_method
from utils.profiling import nvtx_range

from .base import BaseDistiller
from .common import (
    clamp_to_valid_range,
    init_syn_from_real,
    normalized_clamp_bounds,
    real_batch_per_class,
)


def _checkpoint_state(path: Path) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "state_dict" not in state:
        return state
    return state["state_dict"]


class DANCEModelPool:
    """Load DANCE initial/final model pairs and form interval encoders."""

    def __init__(
        self,
        directory: str,
        count: int,
        model: str,
        channel: int,
        num_classes: int,
        im_size: tuple[int, int],
        device: str,
    ):
        if count <= 0:
            raise ValueError("DANCE pretrain.num_models must be positive")
        self.directory = Path(directory)
        self.device = torch.device(device)
        self.initial_states = []
        self.final_states = []
        for index in range(count):
            initial_path = self._checkpoint_path(index, "init")
            final_path = self._checkpoint_path(index, "trained")
            if not initial_path.exists() or not final_path.exists():
                raise FileNotFoundError(
                    f"DANCE 缺少预训练模型对：{initial_path} / {final_path}"
                )
            self.initial_states.append(_checkpoint_state(initial_path))
            self.final_states.append(_checkpoint_state(final_path))
        self.model = model
        self.channel = channel
        self.num_classes = num_classes
        self.im_size = im_size

    def _checkpoint_path(self, index: int, suffix: str) -> Path:
        wrapped = self.directory / f"premodel{index}_{suffix}.pt"
        if wrapped.exists():
            return wrapped
        return self.directory / f"premodel{index}_{suffix}.pth.tar"

    def _new_model(self) -> nn.Module:
        return get_net(
            self.model, self.channel, self.num_classes, self.im_size
        ).to(self.device).eval()

    def sample(self, generator: torch.Generator) -> tuple[nn.Module, nn.Module, int, float]:
        index = int(torch.randint(len(self.initial_states), (), generator=generator))
        alpha = float(torch.rand((), generator=generator))
        interval = self._new_model()
        final = self._new_model()
        initial_state = self.initial_states[index]
        final_state = self.final_states[index]
        mixed_state = {}
        for name, initial_value in initial_state.items():
            final_value = final_state[name]
            mixed_state[name] = (
                alpha * initial_value + (1.0 - alpha) * final_value
                if initial_value.is_floating_point()
                else final_value
            )
        interval.load_state_dict(mixed_state)
        final.load_state_dict(final_state)
        interval.requires_grad_(False)
        final.requires_grad_(False)
        return interval, final, index, alpha


@register_method("dance", "distiller")
class DANCE(BaseDistiller):
    """DANCE inner-class interval matching and inter-class calibration."""

    def __init__(self, args, dst_train, dst_test, device, dist_ctx=None):
        super().__init__(args, dst_train, dst_test, device, dist_ctx=dist_ctx)
        info = self.cfg["dataset_info"]
        self.channel = int(info["channel"])
        self.num_classes = int(info["num_classes"])
        self.im_size = tuple(info["im_size"])
        self.ipc = int(self.cfg["ipc"])
        self.dcfg = self.cfg["distill"]
        self.generator = torch.Generator().manual_seed(int(self.cfg.get("seed", 0)))
        self.calibration_steps = int(self.cfg["calibration_steps"])
        if self.calibration_steps <= 0:
            raise ValueError("DANCE calibration_steps must be positive")
        pretrain = self.cfg["pretrain"]
        self.model_pool = DANCEModelPool(
            pretrain["dir"],
            int(pretrain["num_models"]),
            self.cfg["model"],
            self.channel,
            self.num_classes,
            self.im_size,
            device,
        )
        self.image_min, self.image_max = normalized_clamp_bounds(
            info.get("mean"), info.get("std"), self.device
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
        optimizer = torch.optim.SGD(
            [images],
            lr=float(self.dcfg["image_lr"]),
            momentum=float(self.dcfg["image_momentum"]),
        )
        # DDP：初始化完成后按 rank 分流真实数据采样（rank0 保持原随机流）。
        self._shard_generator(self.generator)
        # 模型对选择（premodel index/alpha 配对）要求各 rank 逐位一致：多 rank 时
        # 改用独立的未分流生成器；单进程与 world_size=1 仍走原单生成器交错流，
        # 数值与改动前逐位一致。
        if self.dist_ctx is not None and self.dist_ctx.world_size > 1:
            pair_generator = torch.Generator().manual_seed(int(self.cfg.get("seed", 0)))
        else:
            pair_generator = self.generator
        # loss 只进 history：用 device 侧 float64 累加器（与 Python float 顺序累加
        # 逐位一致），打印点单次同步，循环结束后一次性物化并重建 history。
        history_meta = []
        inner_loss_sums = []
        calibration_loss_sums = []
        for iteration in range(1, int(self.dcfg["iterations"]) + 1):
            interval_model, final_model, model_index, alpha = self.model_pool.sample(pair_generator)
            real_by_class = real_batch_per_class(
                self.dst_train,
                self.num_classes,
                int(self.dcfg["batch_real_per_class"]),
                generator=self.generator,
                device=self.device,
            )
            inner_loss_sum = torch.zeros((), dtype=torch.float64, device=self.device)
            for class_idx in range(self.num_classes):
                with nvtx_range(f"{self.method_name}.loss"), self._autocast():
                    real_images = real_by_class[class_idx].to(self.device)
                    # labels 按类有序（repeat_interleave），切片等价于布尔掩码但无
                    # nonzero 的隐式 D2H 同步。
                    synthetic_images = images[class_idx * self.ipc : (class_idx + 1) * self.ipc]
                    optimizer.zero_grad(set_to_none=True)
                    real_features = EmbedderPool.forward_embed(interval_model, real_images).detach()
                    synthetic_features = EmbedderPool.forward_embed(interval_model, synthetic_images)
                    loss = (
                        real_features.mean(dim=0) - synthetic_features.mean(dim=0)
                    ).pow(2).sum()
                with nvtx_range(f"{self.method_name}.backward"):
                    loss.backward()
                self._opt_step(optimizer)
                inner_loss_sum += loss.detach()

            calibration_loss_sum = torch.zeros((), dtype=torch.float64, device=self.device)
            for _ in range(self.calibration_steps):
                for class_idx in range(self.num_classes):
                    with nvtx_range(f"{self.method_name}.loss"), self._autocast():
                        synthetic_images = images[class_idx * self.ipc : (class_idx + 1) * self.ipc]
                        synthetic_labels = labels[class_idx * self.ipc : (class_idx + 1) * self.ipc]
                        optimizer.zero_grad(set_to_none=True)
                        loss = F.cross_entropy(
                            final_model(synthetic_images),
                            synthetic_labels,
                        )
                    with nvtx_range(f"{self.method_name}.backward"):
                        loss.backward()
                    self._opt_step(optimizer)
                    calibration_loss_sum += loss.detach()

            if self.image_min is not None and self.image_max is not None:
                with torch.no_grad():
                    images.copy_(
                        clamp_to_valid_range(images, self.image_min, self.image_max)
                    )

            inner_loss_sums.append(inner_loss_sum)
            calibration_loss_sums.append(calibration_loss_sum)
            history_meta.append((iteration, model_index, alpha))
            if self._is_main and (
                iteration == 1 or iteration % int(self.dcfg["log_interval"]) == 0
            ):
                inner_total, calibration_total = torch.stack(
                    [inner_loss_sum, calibration_loss_sum]).cpu().tolist()
                print(
                    f"[dance {iteration}/{self.dcfg['iterations']}] "
                    f"loss={inner_total / self.num_classes:.4f} "
                    f"calibration={calibration_total / (self.calibration_steps * self.num_classes):.4f}"
                )

        # 循环结束后一次性取回并重建 history（键名、顺序、数值与原实现逐位一致；
        # /num_classes 等除法在 float 之后用 Python 完成，运算次序不变）
        inner_totals = torch.stack(inner_loss_sums).cpu().tolist()
        calibration_totals = torch.stack(calibration_loss_sums).cpu().tolist()
        history = [
            {
                "iter": iteration,
                "loss": inner_total / self.num_classes,
                "calibration": calibration_total / (self.calibration_steps * self.num_classes),
                "premodel": model_index,
                "alpha": alpha,
            }
            for (iteration, model_index, alpha), inner_total, calibration_total in zip(
                history_meta, inner_totals, calibration_totals)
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
