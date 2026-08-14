"""Original gradient-matching condensation baselines.

This module implements the algorithmic cores of DC, DSA, DCC, and DSAC:

* DC matches parameter gradients class by class.
* DSA applies the same differentiable augmentation to real and synthetic
  batches before DC gradient matching.
* DCC matches gradients after summing them across classes and uses the
  bi-level warm-up prescribed by the paper.
* DSAC combines DCC with DSA.
"""

import json
from dataclasses import dataclass
from typing import Iterable, List, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from model.nets import get_net
from registry import register_method

from .base import BaseDistiller
from .common import init_syn_from_real, real_batch_per_class


def _distance_wb(gw_syn: torch.Tensor, gw_real: torch.Tensor) -> torch.Tensor:
    """Channel-wise cosine distance used by the official DC implementation."""
    if gw_syn.ndim == 4:
        syn = gw_syn.reshape(gw_syn.shape[0], -1)
        real = gw_real.reshape(gw_real.shape[0], -1)
        return (1 - F.cosine_similarity(syn, real, dim=1, eps=1e-8)).sum()
    if gw_syn.ndim == 2:
        return (1 - F.cosine_similarity(gw_syn, gw_real, dim=1, eps=1e-8)).sum()
    return (gw_syn - gw_real).pow(2).sum()


def _gradient_distance(
    synthetic_grads: Sequence[torch.Tensor],
    real_grads: Sequence[torch.Tensor],
) -> torch.Tensor:
    return sum(
        _distance_wb(grad_syn, grad_real.detach())
        for grad_syn, grad_real in zip(synthetic_grads, real_grads)
    )


@dataclass(frozen=True)
class _AugmentParams:
    brightness: float
    saturation: float
    contrast: float
    crop_x: int
    crop_y: int
    flip: bool
    cutout_x: int
    cutout_y: int
    scale: float
    angle: float


class SiameseDiffAugment:
    """Differentiable image transforms with a single shared transform sample."""

    def __init__(self, strategy: str, pad: int, generator: torch.Generator):
        self.tokens = {token for token in strategy.split("_") if token}
        self.pad = int(pad)
        self.generator = generator

    def _rand(self) -> float:
        return float(torch.rand((), generator=self.generator))

    def _randint(self, upper: int) -> int:
        return int(torch.randint(upper, (), generator=self.generator))

    def sample(self, height: int, width: int) -> _AugmentParams:
        crop_x = self._randint(self.pad * 2 + 1) if self.pad else 0
        crop_y = self._randint(self.pad * 2 + 1) if self.pad else 0
        cutout_h = max(1, height // 2)
        cutout_w = max(1, width // 2)
        return _AugmentParams(
            brightness=(self._rand() - 0.5) * 0.4,
            saturation=0.8 + self._rand() * 0.4,
            contrast=0.8 + self._rand() * 0.4,
            crop_x=crop_x,
            crop_y=crop_y,
            flip=self._rand() < 0.5,
            cutout_x=self._randint(max(1, height - cutout_h + 1)),
            cutout_y=self._randint(max(1, width - cutout_w + 1)),
            scale=0.8 + self._rand() * 0.4,
            angle=(self._rand() - 0.5) * 30.0,
        )

    def apply(self, images: torch.Tensor, params: _AugmentParams) -> torch.Tensor:
        out = images
        if "color" in self.tokens:
            out = out + params.brightness
            mean = out.mean(dim=1, keepdim=True)
            out = (out - mean) * params.saturation + mean
            mean = out.mean(dim=(1, 2, 3), keepdim=True)
            out = (out - mean) * params.contrast + mean
        if "crop" in self.tokens and self.pad:
            height, width = out.shape[-2:]
            out = F.pad(out, (self.pad, self.pad, self.pad, self.pad))
            out = out[:, :, params.crop_y:params.crop_y + height,
                      params.crop_x:params.crop_x + width]
        if "flip" in self.tokens and params.flip:
            out = out.flip(dims=(3,))
        if "cutout" in self.tokens:
            height, width = out.shape[-2:]
            cutout_h = max(1, height // 2)
            cutout_w = max(1, width // 2)
            mask = out.new_ones((height, width))
            mask[params.cutout_x:params.cutout_x + cutout_h,
                 params.cutout_y:params.cutout_y + cutout_w] = 0
            out = out * mask.unsqueeze(0).unsqueeze(0)
        if "scale" in self.tokens or "rotate" in self.tokens:
            radians = params.angle * torch.pi / 180.0 if "rotate" in self.tokens else 0.0
            cos = torch.cos(out.new_tensor(radians))
            sin = torch.sin(out.new_tensor(radians))
            scale = params.scale if "scale" in self.tokens else 1.0
            theta = out.new_tensor([
                [scale * cos, -scale * sin, 0.0],
                [scale * sin, scale * cos, 0.0],
            ]).unsqueeze(0).expand(out.shape[0], -1, -1)
            grid = F.affine_grid(theta, out.shape, align_corners=False)
            out = F.grid_sample(out, grid, padding_mode="reflection", align_corners=False)
        return out


class GradientMatchingDistiller(BaseDistiller):
    """DC-style alternating gradient matching and synthetic-set training."""

    use_dsa = False
    collective_gradients = False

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
        net = get_net(self.cfg["model"], self.channel, self.num_classes, self.im_size)
        return net.to(self.device).train()

    def _augment_pair(
        self,
        real_images: torch.Tensor,
        synthetic_images: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.use_dsa:
            return real_images, synthetic_images
        params = self.augment.sample(*real_images.shape[-2:])
        return self.augment.apply(real_images, params), self.augment.apply(synthetic_images, params)

    def _classwise_gradient_loss(
        self,
        net: nn.Module,
        images: torch.Tensor,
        labels: torch.Tensor,
        real_by_class,
    ) -> torch.Tensor:
        params = tuple(net.parameters())
        loss = images.new_zeros(())
        for class_idx in range(self.num_classes):
            real = real_by_class[class_idx].to(self.device)
            synthetic = images[labels == class_idx]
            real, synthetic = self._augment_pair(real, synthetic)
            real_labels = torch.full(
                (real.shape[0],), class_idx, dtype=torch.long, device=self.device)
            syn_labels = torch.full(
                (synthetic.shape[0],), class_idx, dtype=torch.long, device=self.device)
            real_grads = torch.autograd.grad(
                F.cross_entropy(net(real), real_labels), params, create_graph=False)
            syn_grads = torch.autograd.grad(
                F.cross_entropy(net(synthetic), syn_labels), params, create_graph=True)
            loss = loss + _gradient_distance(syn_grads, real_grads)
        return loss / self.num_classes

    def _collective_gradient_loss(
        self,
        net: nn.Module,
        images: torch.Tensor,
        labels: torch.Tensor,
        real_by_class,
    ) -> torch.Tensor:
        params = tuple(net.parameters())
        real_losses = []
        syn_losses = []
        for class_idx in range(self.num_classes):
            real = real_by_class[class_idx].to(self.device)
            synthetic = images[labels == class_idx]
            real, synthetic = self._augment_pair(real, synthetic)
            real_labels = torch.full(
                (real.shape[0],), class_idx, dtype=torch.long, device=self.device)
            syn_labels = torch.full(
                (synthetic.shape[0],), class_idx, dtype=torch.long, device=self.device)
            real_losses.append(F.cross_entropy(net(real), real_labels))
            syn_losses.append(F.cross_entropy(net(synthetic), syn_labels))
        real_grads = torch.autograd.grad(sum(real_losses), params, create_graph=False)
        syn_grads = torch.autograd.grad(sum(syn_losses), params, create_graph=True)
        return _gradient_distance(syn_grads, real_grads)

    def _use_classwise_warmup(self, iteration: int, inner_step: int) -> bool:
        if not self.collective_gradients:
            return True
        outer_warmup = int(self.cfg.get("outer_warmup", 0))
        inner_warmup = int(self.cfg.get("inner_warmup", 0))
        return iteration <= outer_warmup or inner_step <= inner_warmup

    def _train_network_on_synthetic(
        self,
        net: nn.Module,
        optimizer: torch.optim.Optimizer,
        images: torch.Tensor,
        labels: torch.Tensor,
    ) -> None:
        for _ in range(int(self.cfg.get("student_steps", 1))):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(images.detach()), labels)
            loss.backward()
            optimizer.step()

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
        reinit_interval = int(self.cfg.get("network_reinit_interval", 1))
        if reinit_interval <= 0:
            raise ValueError("network_reinit_interval 必须为正数")

        net = None
        net_optimizer = None
        history = []
        for iteration in range(1, int(self.dcfg["iterations"]) + 1):
            if net is None or (iteration - 1) % reinit_interval == 0:
                net = self._new_network()
                net_optimizer = torch.optim.SGD(
                    net.parameters(),
                    lr=float(self.cfg.get("student_lr", 0.01)),
                    momentum=float(self.cfg.get("student_momentum", 0.0)),
                )
            inner_step = (iteration - 1) % reinit_interval + 1
            real_by_class = real_batch_per_class(
                self.dst_train,
                self.num_classes,
                int(self.dcfg["batch_real_per_class"]),
                generator=self.generator,
            )
            image_optimizer.zero_grad(set_to_none=True)
            classwise = self._use_classwise_warmup(iteration, inner_step)
            loss = (
                self._classwise_gradient_loss(net, images, labels, real_by_class)
                if classwise
                else self._collective_gradient_loss(net, images, labels, real_by_class)
            )
            loss.backward()
            image_optimizer.step()
            self._train_network_on_synthetic(net, net_optimizer, images, labels)

            record = {
                "iter": iteration,
                "loss": float(loss.detach()),
                "mode": "classwise" if classwise else "collective",
            }
            history.append(record)
            if iteration == 1 or iteration % int(self.dcfg["log_interval"]) == 0:
                print(
                    f"[{self.method_name} {iteration}/{self.dcfg['iterations']}] "
                    f"loss={record['loss']:.4f} mode={record['mode']}"
                )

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


@register_method("dc", "distiller")
class DC(GradientMatchingDistiller):
    """Dataset Condensation with Gradient Matching."""


@register_method("dsa", "distiller")
class DSA(GradientMatchingDistiller):
    """DC with differentiable Siamese augmentation."""

    use_dsa = True


@register_method("dcc", "distiller")
class DCC(GradientMatchingDistiller):
    """Dataset Condensation with Contrastive Signals."""

    collective_gradients = True


@register_method("dsac", "distiller")
class DSAC(DCC):
    """DCC with differentiable Siamese augmentation."""

    use_dsa = True
