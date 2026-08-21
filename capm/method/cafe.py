"""CAFE: Learning to Condense Dataset by Aligning Features."""

import json
from collections import deque
from contextlib import contextmanager
from typing import Iterator, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from model.nets import get_net
from registry import register_method
from utils.diffaugment import DiffAugmentParams, diff_augment_official_siamese

from .base import BaseDistiller
from .common import init_syn_from_real, real_batch_per_class
from .gradient_matching import SiameseDiffAugment


@contextmanager
def _record_features(net: nn.Module) -> Iterator[list[torch.Tensor]]:
    """Record one output per convolution block, excluding the classifier."""
    if not hasattr(net, "get_last_layer"):
        raise ValueError("CAFE requires a network that exposes get_last_layer()")
    last_layer = net.get_last_layer()
    blocks = [
        module for module in net.modules()
        if module is not net
        and module is not last_layer
        and isinstance(module, (nn.AvgPool2d, nn.AdaptiveAvgPool2d))
    ]
    if not blocks:
        raise ValueError("CAFE requires convolution blocks ending in average pooling")

    outputs: list[torch.Tensor] = []
    hooks = [
        module.register_forward_hook(lambda _m, _inputs, output: outputs.append(output))
        for module in blocks
    ]
    try:
        yield outputs
    finally:
        for hook in hooks:
            hook.remove()


def _forward_features(net: nn.Module, images: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
    with _record_features(net) as features:
        logits = net(images)
    if not features:
        raise RuntimeError("CAFE 未能从当前模型捕获中间特征")
    return logits, features


def _feature_means(features: Sequence[torch.Tensor]) -> list[torch.Tensor]:
    return [feature.flatten(start_dim=1).mean(dim=0) for feature in features]


class CAFEDistiller(BaseDistiller):
    """Feature alignment and discrimination with CAFE's dynamic loop."""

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
        self.diffaug_impl = str(self.cfg.get("diffaug_impl", "local"))
        self.official_aug_params = DiffAugmentParams()
        self.augment = SiameseDiffAugment(
            str(self.cfg.get("dsa_strategy", "color_crop_cutout_flip_scale_rotate")),
            int(self.cfg.get("dsa_pad", 4)),
            self.generator,
        )

    def _new_network(self) -> nn.Module:
        return get_net(
            self.cfg["model"], self.channel, self.num_classes, self.im_size
        ).to(self.device).train()

    def _augment_pair(
        self, real_images: torch.Tensor, synthetic_images: torch.Tensor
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
        params = self.augment.sample(*real_images.shape[-2:])
        return self.augment.apply(real_images, params), self.augment.apply(synthetic_images, params)

    def _matching_and_discrimination_loss(
        self,
        net: nn.Module,
        images: torch.Tensor,
        labels: torch.Tensor,
        real_by_class,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute CAFE's layer-wise feature alignment and contrastive loss."""
        net.requires_grad_(False)
        real_means = []
        synthetic_means = []
        for class_idx in range(self.num_classes):
            real = real_by_class[class_idx].to(self.device)
            synthetic = images[labels == class_idx]
            real, synthetic = self._augment_pair(real, synthetic)
            _, real_features = _forward_features(net, real)
            _, syn_features = _forward_features(net, synthetic)
            real_means.append([mean.detach() for mean in _feature_means(real_features)])
            synthetic_means.append(_feature_means(syn_features))

        feature_loss = images.new_zeros(())
        discrimination_loss = images.new_zeros(())
        temperature = float(self.cfg["temperature"])
        for layer_idx in range(len(real_means[0])):
            real_layer = torch.stack([means[layer_idx] for means in real_means])
            syn_layer = torch.stack([means[layer_idx] for means in synthetic_means])
            feature_loss = feature_loss + (real_layer - syn_layer).pow(2).sum()

            real_normalized = F.normalize(real_layer, dim=1, eps=1e-8)
            syn_normalized = F.normalize(syn_layer, dim=1, eps=1e-8)
            logits = syn_normalized @ real_normalized.T / temperature
            targets = torch.arange(self.num_classes, device=self.device)
            discrimination_loss = discrimination_loss + F.cross_entropy(logits, targets)

        return feature_loss, discrimination_loss

    @torch.no_grad()
    def _prototype_accuracy(
        self,
        net: nn.Module,
        images: torch.Tensor,
        labels: torch.Tensor,
        real_by_class,
    ) -> float:
        """Measure outer-loop convergence with a synthetic feature classifier."""
        net.requires_grad_(False)
        _, synthetic_features = _forward_features(net, images)
        synthetic_last = synthetic_features[-1].flatten(start_dim=1)
        prototypes = torch.stack([
            synthetic_last[labels == class_idx].mean(dim=0)
            for class_idx in range(self.num_classes)
        ])
        correct = 0
        total = 0
        for class_idx in range(self.num_classes):
            real = real_by_class[class_idx].to(self.device)
            _, real_features = _forward_features(net, real)
            distances = torch.cdist(real_features[-1].flatten(start_dim=1), prototypes)
            correct += int(distances.argmin(dim=1).eq(class_idx).sum())
            total += real.shape[0]
        return correct / max(1, total)

    @torch.no_grad()
    def _network_accuracy(self, net: nn.Module, real_by_class) -> float:
        correct = 0
        total = 0
        for class_idx in range(self.num_classes):
            real = real_by_class[class_idx].to(self.device)
            labels = torch.full(
                (real.shape[0],), class_idx, dtype=torch.long, device=self.device)
            correct += int(net(real).argmax(dim=1).eq(labels).sum())
            total += real.shape[0]
        return correct / max(1, total)

    def _outer_loop(
        self,
        net: nn.Module,
        image_optimizer: torch.optim.Optimizer,
        images: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[float, float, int]:
        accuracies = deque(maxlen=int(self.cfg["outer_window"]))
        latest_match = 0.0
        latest_discrimination = 0.0
        for step in range(1, int(self.cfg["outer_max_steps"]) + 1):
            real_by_class = real_batch_per_class(
                self.dst_train,
                self.num_classes,
                int(self.dcfg["batch_real_per_class"]),
                generator=self.generator,
            )
            image_optimizer.zero_grad(set_to_none=True)
            matching, discrimination = self._matching_and_discrimination_loss(
                net, images, labels, real_by_class)
            loss = matching + float(self.cfg["beta"]) * discrimination
            loss.backward()
            image_optimizer.step()
            latest_match = float(matching.detach())
            latest_discrimination = float(discrimination.detach())

            accuracy = self._prototype_accuracy(net, images, labels, real_by_class)
            accuracies.append(accuracy)
            if (
                len(accuracies) == accuracies.maxlen
                and max(accuracies) - min(accuracies) <= float(self.cfg["outer_tolerance"])
            ):
                return latest_match, latest_discrimination, step
        return latest_match, latest_discrimination, int(self.cfg["outer_max_steps"])

    def _inner_loop(
        self,
        net: nn.Module,
        network_optimizer: torch.optim.Optimizer,
        images: torch.Tensor,
        labels: torch.Tensor,
    ) -> int:
        net.requires_grad_(True)
        previous_accuracy = None
        for step in range(1, int(self.cfg["inner_max_steps"]) + 1):
            network_optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(images.detach()), labels)
            loss.backward()
            network_optimizer.step()

            real_by_class = real_batch_per_class(
                self.dst_train,
                self.num_classes,
                int(self.dcfg["batch_real_per_class"]),
                generator=self.generator,
            )
            accuracy = self._network_accuracy(net, real_by_class)
            if (
                previous_accuracy is not None
                and accuracy - previous_accuracy >= float(self.cfg["inner_tolerance"])
            ):
                return step
            previous_accuracy = accuracy
        return int(self.cfg["inner_max_steps"])

    def _adjust_image_lr(self, image_optimizer: torch.optim.Optimizer, iteration: int) -> None:
        lr = float(self.dcfg["image_lr"])
        for milestone in self.cfg.get("image_lr_milestones", [1200, 1600, 1800]):
            if iteration >= int(milestone):
                lr *= 0.5
        for group in image_optimizer.param_groups:
            group["lr"] = lr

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
        history = []
        for iteration in range(1, int(self.dcfg["iterations"]) + 1):
            self._adjust_image_lr(image_optimizer, iteration)
            net = self._new_network()
            network_optimizer = torch.optim.SGD(
                net.parameters(),
                lr=float(self.cfg["network_lr"]),
                momentum=float(self.cfg["network_momentum"]),
                weight_decay=float(self.cfg["network_weight_decay"]),
            )
            matching, discrimination, outer_steps = self._outer_loop(
                net, image_optimizer, images, labels)
            inner_steps = self._inner_loop(net, network_optimizer, images, labels)
            record = {
                "iter": iteration,
                "loss": matching + float(self.cfg["beta"]) * discrimination,
                "feature_alignment": matching,
                "discrimination": discrimination,
                "outer_steps": outer_steps,
                "inner_steps": inner_steps,
            }
            history.append(record)
            if iteration == 1 or iteration % int(self.dcfg["log_interval"]) == 0:
                print(
                    f"[{self.method_name} {iteration}/{self.dcfg['iterations']}] "
                    f"loss={record['loss']:.4f} "
                    f"outer={outer_steps} inner={inner_steps}"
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


@register_method("cafe", "distiller")
class CAFE(CAFEDistiller):
    """CAFE without differentiable augmentation."""


@register_method("cafe_dsa", "distiller")
class CAFEDSA(CAFEDistiller):
    """CAFE with differentiable Siamese augmentation."""

    use_dsa = True
