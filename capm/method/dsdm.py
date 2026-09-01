"""DSDM: Diversified Semantic Distribution Matching for Dataset Distillation."""

import json

import torch
from torch import nn

from model.embedder_pool import EmbedderPool
from registry import register_method
from utils.diffaugment import (
    DiffAugmentParams,
    diff_augment_official,
    diff_augment_official_siamese,
)
from utils.profiling import nvtx_range

from .base import BaseDistiller
from .common import (
    clamp_to_valid_range,
    init_syn_from_real,
    normalized_clamp_bounds,
    real_batch_per_class,
)
from .gradient_matching import SiameseDiffAugment
from .idc import MultiFormation


def _distance(left: torch.Tensor, right: torch.Tensor, metric: str) -> torch.Tensor:
    if metric == "l1":
        return (left - right).abs().sum()
    if metric == "cos":
        left = left.reshape(1, -1)
        right = right.reshape(1, -1)
        return 1 - torch.nn.functional.cosine_similarity(left, right, dim=1, eps=1e-8).sum()
    return (left - right).pow(2).sum()


class DSDMDistiller(BaseDistiller):
    """Pretrained semantic matching with covariance and prototype smoothing.

    Mirrors the official implementation (Li-Hongcheng/DSDM, ACM MM 2024):
    per iteration one pretrained view is sampled, each class takes its own
    optimizer step on prototype + covariance (+ historical prototype) matching,
    stored pixels are clamped to the valid range every iteration, and the
    per-class history prototypes are refreshed after the class loop from the
    updated images under a fresh decode+augment pass.
    """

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
        # Condensation-time augmentation follows the official ``aug_type``
        # (color_crop_cutout) with every family applied (aug_mode "M");
        # ``dsa_strategy`` only drives the evaluation harness (official eval
        # drops cutout when mixup='cut').
        self.distill_dsa_strategy = str(self.cfg.get(
            "distill_dsa_strategy",
            str(self.cfg["dsa_strategy"]),
        ))
        self.distill_aug_params = DiffAugmentParams(aug_mode="M")
        pool_cfg = self.cfg["pool"]
        self.pool = EmbedderPool(
            archs=pool_cfg["archs"],
            checkpoint_epochs=pool_cfg["checkpoint_epochs"],
            checkpoint_dir=pool_cfg["ckpt_dir"],
            dataset_name=self.cfg["dataset"],
            channel=self.channel,
            num_classes=self.num_classes,
            im_size=self.im_size,
            device=device,
        )
        self.decoder = MultiFormation(
            int(self.cfg["factor"]),
            str(self.cfg["decode_type"]),
            self.im_size,
            float(self.cfg["decoder_pad_value"]),
            self.generator,
        )
        self.augment = SiameseDiffAugment(
            self.distill_dsa_strategy,
            int(self.cfg["dsa_pad"]),
            self.generator,
        )
        # Official DSDM works in [0, 1] pixel space and clamps the stored
        # images to [0, 1] at every iteration; images here live in normalized
        # space, so clamp to the mapped valid range instead.
        self.image_min, self.image_max = normalized_clamp_bounds(
            info.get("mean"), info.get("std"), self.device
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
                self.distill_dsa_strategy,
                self.generator,
                params=self.distill_aug_params,
            )
        if self.diffaug_impl != "local":
            raise ValueError(f"Unknown diffaug_impl: {self.diffaug_impl}")
        params = self.augment.sample(*self.im_size)
        return self.augment.apply(real_images, params), self.augment.apply(
            synthetic_images, params
        )

    def _augment_batch(self, images: torch.Tensor) -> torch.Tensor:
        """Single-batch augmentation for the history-prototype refresh."""
        if not self.use_dsa:
            return images
        if self.diffaug_impl == "official":
            seed = int(torch.randint(0, 100000, (), generator=self.generator))
            return diff_augment_official(
                images,
                self.distill_dsa_strategy,
                seed=seed,
                params=self.distill_aug_params,
            )
        if self.diffaug_impl != "local":
            raise ValueError(f"Unknown diffaug_impl: {self.diffaug_impl}")
        params = self.augment.sample(*self.im_size)
        return self.augment.apply(images, params)

    def _sample_synthetic(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        class_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        selected = images[labels == class_idx]
        selected_labels = labels[labels == class_idx]
        decoded, decoded_labels = self.decoder.decode(
            selected, selected_labels, int(self.cfg["batch_syn_max"]))
        return self.decoder.subsample(
            decoded, decoded_labels, int(self.cfg["batch_syn_max"]))

    def _loss(
        self,
        net: nn.Module,
        real_images: torch.Tensor,
        synthetic_images: torch.Tensor,
        history_prototype: torch.Tensor | None,
    ) -> torch.Tensor:
        real_features = EmbedderPool.forward_embed(net, real_images).detach()
        synthetic_features = EmbedderPool.forward_embed(net, synthetic_images)
        real_prototype = real_features.mean(dim=0)
        synthetic_prototype = synthetic_features.mean(dim=0)

        prototype_loss = _distance(
            synthetic_prototype, real_prototype, str(self.cfg["metric"]))
        real_centered = real_features - real_prototype
        synthetic_centered = synthetic_features - synthetic_prototype
        real_covariance = real_centered.T @ real_centered / max(1, real_features.shape[0] - 1)
        synthetic_covariance = synthetic_centered.T @ synthetic_centered / max(
            1, synthetic_features.shape[0] - 1)
        semantic_loss = (
            float(self.cfg["cov_weight"])
            * _distance(synthetic_covariance, real_covariance, str(self.cfg["metric"]))
            / synthetic_prototype.numel()
        )
        smooth_loss = synthetic_images.new_zeros(())
        if history_prototype is not None:
            smooth_loss = (
                float(self.cfg["history_prototype_weight"])
                * _distance(
                    synthetic_prototype,
                    history_prototype.to(synthetic_prototype.device),
                    str(self.cfg["metric"]),
                )
                / synthetic_prototype.numel()
            )
        return prototype_loss + semantic_loss + smooth_loss

    def _expanded_artifact(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        data = []
        targets = []
        for class_idx in range(self.num_classes):
            output, output_labels = self.decoder.decode(
                images[labels == class_idx],
                labels[labels == class_idx],
                bound=-1,
            )
            data.append(output)
            targets.append(output_labels)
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
        # DDP：初始化完成后按 rank 分流真实数据采样（rank0 保持原随机流）。
        # view 采样、decode、增广与真实采样共用 self.generator；拆分随机流会
        # 改变单进程数值，故整体分流——各 rank 的 view+batch+增广构成
        # batch-ensemble 成员，经 _opt_step 平均梯度后合成图各 rank 一致。
        self._shard_generator(self.generator)
        history_prototypes: list[torch.Tensor | None] = [None] * self.num_classes
        # loss 只进 history：用 device 侧 float64 累加器（与 Python float 顺序累加
        # 逐位一致），打印点单次同步，循环结束后一次性物化并重建 history。
        loss_sums = []
        history_meta = []

        for iteration in range(1, int(self.dcfg["iterations"]) + 1):
            view = self.pool.sample_views(1, self.generator)[0]
            net = self.pool.get(view)
            real_by_class = real_batch_per_class(
                self.dst_train,
                self.num_classes,
                int(self.dcfg["batch_real_per_class"]),
                generator=self.generator,
                device=self.device,
            )
            loss_sum = torch.zeros((), dtype=torch.float64, device=self.device)
            for class_idx in range(self.num_classes):
                optimizer.zero_grad(set_to_none=True)
                with nvtx_range(f"{self.method_name}.loss"), self._autocast():
                    real_images = real_by_class[class_idx].to(self.device)
                    synthetic_images, _ = self._sample_synthetic(images, labels, class_idx)
                    real_images, synthetic_images = self._augment_pair(
                        real_images, synthetic_images)
                    prior = (
                        history_prototypes[class_idx]
                        if iteration > int(self.cfg["smooth_start_iteration"])
                        else None
                    )
                    loss = self._loss(net, real_images, synthetic_images, prior)
                with nvtx_range(f"{self.method_name}.backward"):
                    loss.backward()
                self._opt_step(optimizer)
                loss_sum += loss.detach()

            # Official DSDM refreshes the per-class history prototypes after
            # the class loop: the updated images are re-decoded and freshly
            # augmented under no_grad, then folded into the EMA (the EMA warms
            # up from iteration 1; the smooth loss activates after
            # smooth_start_iteration).
            with torch.no_grad():
                for class_idx in range(self.num_classes):
                    prototype_images, _ = self._sample_synthetic(images, labels, class_idx)
                    prototype_images = self._augment_batch(prototype_images)
                    prototype = EmbedderPool.forward_embed(
                        net, prototype_images).mean(dim=0)
                    prior = history_prototypes[class_idx]
                    history_prototypes[class_idx] = (
                        prototype
                        if prior is None
                        else (1.0 - float(self.cfg["smooth_factor"])) * prototype
                        + float(self.cfg["smooth_factor"]) * prior
                    )

            if self.image_min is not None and self.image_max is not None:
                with torch.no_grad():
                    images.copy_(
                        clamp_to_valid_range(images, self.image_min, self.image_max)
                    )

            view_name = self.pool.view_name(view)
            loss_sums.append(loss_sum)
            history_meta.append((iteration, view_name))
            if self._is_main and (
                iteration == 1 or iteration % int(self.dcfg["log_interval"]) == 0
            ):
                print(
                    f"[dsdm {iteration}/{self.dcfg['iterations']}] "
                    f"loss={float(loss_sum) / self.num_classes:.4f} view={view_name}"
                )

        loss_totals = torch.stack(loss_sums).cpu().tolist()
        history = [
            {"iter": iteration, "loss": loss_total / self.num_classes, "view": view_name}
            for (iteration, view_name), loss_total in zip(history_meta, loss_totals)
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


@register_method("dsdm", "distiller")
class DSDM(DSDMDistiller):
    """Registered DSDM entrypoint."""
