"""DANCE: Dual-View Distribution Alignment for Dataset Condensation."""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from model.embedder_pool import EmbedderPool
from model.nets import get_net
from registry import register_method
from utils.diffaugment import (
    DiffAugmentParams,
    diff_augment_official,
    diff_augment_official_siamese,
)
from utils.profiling import nvtx_range

from .base import BaseDistiller
from .common import init_syn_from_real, real_batch_per_class
from .gradient_matching import SiameseDiffAugment
from .idc import MultiFormation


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


class DANCEDistiller(BaseDistiller):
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
        self.use_dsa = bool(self.cfg.get("dsa", True))
        self.diffaug_impl = str(self.cfg.get("diffaug_impl", "local"))
        self.official_aug_params = DiffAugmentParams()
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
        self.decoder = MultiFormation(
            int(self.cfg["factor"]),
            str(self.cfg["decode_type"]),
            self.im_size,
            float(self.cfg["decoder_pad_value"]),
            self.generator,
        )
        self.augment = SiameseDiffAugment(
            str(self.cfg["dsa_strategy"]),
            int(self.cfg["dsa_pad"]),
            self.generator,
        )

    def _augment_pair(
        self,
        real_images: torch.Tensor,
        synthetic_images: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.use_dsa:
            return real_images, synthetic_images
        if self.diffaug_impl == "official":
            return diff_augment_official_siamese(
                real_images,
                synthetic_images,
                str(self.cfg["dsa_strategy"]),
                self.generator,
                params=self.official_aug_params,
            )
        if self.diffaug_impl != "local":
            raise ValueError(f"Unknown diffaug_impl: {self.diffaug_impl}")
        params = self.augment.sample(*self.im_size)
        return self.augment.apply(real_images, params), self.augment.apply(
            synthetic_images, params
        )

    def _augment_single(self, images: torch.Tensor) -> torch.Tensor:
        if not self.use_dsa:
            return images
        if self.diffaug_impl == "official":
            seed = int(torch.randint(0, 100000, (), generator=self.generator))
            return diff_augment_official(
                images,
                str(self.cfg["dsa_strategy"]),
                seed=seed,
                params=self.official_aug_params,
            )
        if self.diffaug_impl != "local":
            raise ValueError(f"Unknown diffaug_impl: {self.diffaug_impl}")
        params = self.augment.sample(*self.im_size)
        return self.augment.apply(images, params)

    def _synthetic_class(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        class_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        decoded, decoded_labels = self.decoder.decode(
            images[labels == class_idx],
            labels[labels == class_idx],
            int(self.cfg["batch_syn_max"]),
        )
        return self.decoder.subsample(
            decoded, decoded_labels, int(self.cfg["batch_syn_max"]))

    def _expanded_artifact(
        self, images: torch.Tensor, labels: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        data = []
        targets = []
        for class_idx in range(self.num_classes):
            decoded, decoded_labels = self.decoder.decode(
                images[labels == class_idx], labels[labels == class_idx], bound=-1)
            data.append(decoded)
            targets.append(decoded_labels)
        return torch.cat(data).detach().cpu(), torch.cat(targets).detach().cpu()

    def distill(self):
        images, labels = init_syn_from_real(
            self.dst_train,
            self.num_classes,
            self.ipc,
            self.channel,
            self.im_size,
            generator=self.generator,
            init=str(self.cfg.get("init", "real")),
            factor=int(self.cfg.get("factor", 1)),
        )
        images = nn.Parameter(images.to(self.device))
        labels = labels.to(self.device)
        optimizer = torch.optim.SGD(
            [images],
            lr=float(self.dcfg["image_lr"]),
            momentum=float(self.dcfg["image_momentum"]),
        )
        # DDP：初始化完成后按 rank 分流真实数据采样/增广（rank0 保持原随机流）。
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
                    synthetic_images, _ = self._synthetic_class(images, labels, class_idx)
                    real_images, synthetic_images = self._augment_pair(
                        real_images, synthetic_images)
                    optimizer.zero_grad(set_to_none=True)
                    real_features = EmbedderPool.forward_embed(interval_model, real_images).detach()
                    synthetic_features = EmbedderPool.forward_embed(interval_model, synthetic_images)
                    loss = (
                        real_features.mean(dim=0) - synthetic_features.mean(dim=0)
                    ).pow(2).sum()
                with nvtx_range(f"{self.method_name}.backward"):
                    loss.backward()
                self._opt_step(optimizer)
                self._clamp_images(images)
                inner_loss_sum += loss.detach()

            calibration_loss_sum = torch.zeros((), dtype=torch.float64, device=self.device)
            for _ in range(self.calibration_steps):
                for class_idx in range(self.num_classes):
                    with nvtx_range(f"{self.method_name}.loss"), self._autocast():
                        synthetic_images, synthetic_labels = self._synthetic_class(
                            images, labels, class_idx)
                        optimizer.zero_grad(set_to_none=True)
                        loss = F.cross_entropy(
                            final_model(self._augment_single(synthetic_images)),
                            synthetic_labels,
                        )
                    with nvtx_range(f"{self.method_name}.backward"):
                        loss.backward()
                    self._opt_step(optimizer)
                    self._clamp_images(images)
                    calibration_loss_sum += loss.detach()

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
        output_images, output_labels = self._expanded_artifact(images, labels)
        if self._is_main:
            with open(self.out_dir / "history.json", "w", encoding="utf-8") as file:
                json.dump(history, file, ensure_ascii=False, indent=1)
        return {
            "images": output_images,
            "labels": output_labels,
            "info": {
                "final_loss": history[-1]["loss"],
                "iterations": int(self.dcfg["iterations"]),
                "expanded_samples": int(output_images.shape[0]),
            },
        }


@register_method("dance", "distiller")
class DANCE(DANCEDistiller):
    """Registered DANCE entrypoint."""
