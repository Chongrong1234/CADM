"""OPTICAL: OT contribution allocation on top of distribution matching."""

import json

import torch
from torch import nn

from loss.optimal_transport import optical_dm_loss
from model.embedder_pool import EmbedderPool
from model.nets import get_net
from registry import register_method
from utils.diffaugment import DiffAugmentParams, diff_augment_official_siamese
from utils.profiling import nvtx_range

from .base import BaseDistiller
from .common import init_syn_from_real, real_batch_per_class
from .gradient_matching import SiameseDiffAugment


class OPTICALDistiller(BaseDistiller):
    """OPTICAL's matching-and-approximating objective with DM as its base."""

    def __init__(self, args, dst_train, dst_test, device, dist_ctx=None):
        super().__init__(args, dst_train, dst_test, device, dist_ctx=dist_ctx)
        info = self.cfg["dataset_info"]
        self.channel = int(info["channel"])
        self.num_classes = int(info["num_classes"])
        self.im_size = tuple(info["im_size"])
        self.ipc = int(self.cfg["ipc"])
        self.dcfg = self.cfg["distill"]
        self.generator = torch.Generator().manual_seed(int(self.cfg.get("seed", 0)))
        self.use_dsa = bool(self.cfg.get("dsa", False))
        self.diffaug_impl = str(self.cfg.get("diffaug_impl", "local"))
        self.official_aug_params = DiffAugmentParams()
        self.augment = SiameseDiffAugment(
            str(self.cfg.get("dsa_strategy", "color_crop_cutout_flip_scale_rotate")),
            int(self.cfg.get("dsa_pad", 4)),
            self.generator,
        )

    def _new_network(self) -> nn.Module:
        net = get_net(
            self.cfg["model"], self.channel, self.num_classes, self.im_size
        ).to(self.device)
        net.requires_grad_(False)
        return net.eval()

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
                str(self.cfg.get("dsa_strategy", "color_crop_cutout_flip_scale_rotate")),
                self.generator,
                params=self.official_aug_params,
            )
        if self.diffaug_impl != "local":
            raise ValueError(f"Unknown diffaug_impl: {self.diffaug_impl}")
        params = self.augment.sample(*self.im_size)
        return self.augment.apply(real_images, params), self.augment.apply(
            synthetic_images, params
        )

    def _class_loss(
        self,
        net: nn.Module,
        real_images: torch.Tensor,
        synthetic_images: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        real_features = EmbedderPool.forward_embed(net, real_images).detach()
        synthetic_features = EmbedderPool.forward_embed(net, synthetic_images)
        return optical_dm_loss(
            real_features,
            synthetic_features,
            self.cfg["kernel_variances"],
            float(self.cfg["entropic_regularization"]),
            int(self.cfg["sinkhorn_iterations"]),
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
            momentum=float(self.dcfg["image_momentum"]),
        )
        # DDP：初始化完成后按 rank 分流真实数据采样与增广（rank0 保持原随机流）。
        self._shard_generator(self.generator)
        # 只进 history 的标量延迟物化：每 iteration 存 detach 张量，打印点单次同步，
        # 循环结束后一次性取回并重建 history（数值与原实现逐位一致）。
        loss_records = []
        entropy_records = []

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
                total = images.new_zeros(())
                entropy = images.new_zeros(())
                for class_idx in range(self.num_classes):
                    real_images, synthetic_images = self._augment_pair(
                        real_by_class[class_idx].to(self.device),
                        images[labels == class_idx],
                    )
                    loss, plan = self._class_loss(
                        net,
                        real_images,
                        synthetic_images,
                    )
                    total = total + loss
                    probabilities = plan / plan.sum()
                    entropy = entropy - (
                        probabilities * probabilities.log()
                    ).sum()
                loss = total / self.num_classes
            with nvtx_range(f"{self.method_name}.backward"):
                loss.backward()
            self._opt_step(image_optimizer)
            self._clamp_images(images)

            loss_record = loss.detach()
            entropy_record = (entropy / self.num_classes).detach()
            loss_records.append(loss_record)
            entropy_records.append(entropy_record)
            if self._is_main and (
                iteration == 1 or iteration % int(self.dcfg["log_interval"]) == 0
            ):
                loss_value, entropy_value = torch.stack(
                    [loss_record, entropy_record]).cpu().tolist()
                print(
                    f"[optical {iteration}/{self.dcfg['iterations']}] "
                    f"loss={loss_value:.4f} "
                    f"entropy={entropy_value:.4f}"
                )

        loss_values = torch.stack(loss_records).cpu().tolist()
        entropy_values = torch.stack(entropy_records).cpu().tolist()
        history = [
            {
                "iter": iteration,
                "loss": loss_value,
                "allocation_entropy": entropy_value,
            }
            for iteration, (loss_value, entropy_value) in enumerate(
                zip(loss_values, entropy_values), start=1)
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


@register_method("optical", "distiller")
class OPTICAL(OPTICALDistiller):
    """Registered OPTICAL entrypoint."""
