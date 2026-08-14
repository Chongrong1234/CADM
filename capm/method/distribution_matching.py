"""Distribution-matching baselines with random frozen encoders."""

import json
from typing import Callable

import torch
from torch import nn

from model.embedder_pool import EmbedderPool
from model.nets import get_net
from registry import register_method

from .base import BaseDistiller
from .common import init_syn_from_real, real_batch_per_class
from .gradient_matching import SiameseDiffAugment


def _multi_kernel_mmd(
    real: torch.Tensor,
    synthetic: torch.Tensor,
    scales: list[float],
) -> torch.Tensor:
    """Biased multi-kernel MMD with data-dependent RBF bandwidth."""
    joined = torch.cat((real.detach(), synthetic.detach()), dim=0)
    distances = torch.pdist(joined).square()
    bandwidth = distances.median().clamp_min(1e-6)

    def kernel(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        squared = torch.cdist(left, right).square()
        return sum(torch.exp(-squared / (bandwidth * scale)) for scale in scales)

    return (
        kernel(real, real).mean()
        + kernel(synthetic, synthetic).mean()
        - 2 * kernel(real, synthetic).mean()
    )


class RandomFeatureDistiller(BaseDistiller):
    """Match distributions under a newly sampled frozen encoder each step."""

    feature_loss: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    use_dsa = False

    def __init__(self, args, dst_train, dst_test, device):
        super().__init__(args, dst_train, dst_test, device)
        info = self.cfg["dataset_info"]
        self.channel = int(info["channel"])
        self.num_classes = int(info["num_classes"])
        self.im_size = tuple(info["im_size"])
        self.ipc = int(self.cfg["ipc"])
        self.dcfg = self.cfg["distill"]
        self.generator = torch.Generator().manual_seed(int(self.cfg.get("seed", 0)))
        self.augment = SiameseDiffAugment(
            str(self.cfg.get("dsa_strategy", "color_crop_cutout_flip_scale_rotate")),
            int(self.cfg.get("dsa_pad", 4)),
            self.generator,
        )

    def _new_network(self) -> nn.Module:
        net = get_net(
            self.cfg["model"], self.channel, self.num_classes, self.im_size
        ).to(self.device).eval()
        net.requires_grad_(False)
        return net

    def _augment_pair(
        self,
        real_images: torch.Tensor,
        synthetic_images: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.use_dsa:
            return real_images, synthetic_images
        params = self.augment.sample(*real_images.shape[-2:])
        return self.augment.apply(real_images, params), self.augment.apply(synthetic_images, params)

    def _distribution_loss(
        self,
        net: nn.Module,
        images: torch.Tensor,
        labels: torch.Tensor,
        real_by_class,
    ) -> torch.Tensor:
        total = images.new_zeros(())
        for class_idx in range(self.num_classes):
            real = real_by_class[class_idx].to(self.device)
            synthetic = images[labels == class_idx]
            real, synthetic = self._augment_pair(real, synthetic)
            real_features = EmbedderPool.forward_embed(net, real).detach()
            synthetic_features = EmbedderPool.forward_embed(net, synthetic)
            total = total + self.feature_loss(real_features, synthetic_features)
        return total / self.num_classes

    def distill(self):
        images, labels = init_syn_from_real(
            self.dst_train,
            self.num_classes,
            self.ipc,
            self.channel,
            self.im_size,
            generator=self.generator,
        )
        images = nn.Parameter(images.to(self.device))
        labels = labels.to(self.device)
        image_optimizer = torch.optim.SGD(
            [images],
            lr=float(self.dcfg["image_lr"]),
            momentum=float(self.cfg.get("image_momentum", 0.5)),
        )
        history = []
        for iteration in range(1, int(self.dcfg["iterations"]) + 1):
            net = self._new_network()
            real_by_class = real_batch_per_class(
                self.dst_train,
                self.num_classes,
                int(self.dcfg["batch_real_per_class"]),
                generator=self.generator,
            )
            image_optimizer.zero_grad(set_to_none=True)
            loss = self._distribution_loss(net, images, labels, real_by_class)
            loss.backward()
            image_optimizer.step()

            record = {"iter": iteration, "loss": float(loss.detach())}
            history.append(record)
            if iteration == 1 or iteration % int(self.dcfg["log_interval"]) == 0:
                print(f"[{self.method_name} {iteration}/{self.dcfg['iterations']}] "
                      f"loss={record['loss']:.4f}")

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


@register_method("m3d", "distiller")
class M3D(RandomFeatureDistiller):
    """Dataset Condensation by Minimizing MMD."""

    def feature_loss(self, real: torch.Tensor, synthetic: torch.Tensor) -> torch.Tensor:
        return _multi_kernel_mmd(
            real,
            synthetic,
            [float(scale) for scale in self.cfg.get("kernel_scales", [0.5, 1.0, 2.0])],
        )
