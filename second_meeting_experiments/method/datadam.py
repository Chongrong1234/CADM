"""DataDAM: Efficient Dataset Distillation with Attention Matching."""

import json
from contextlib import contextmanager
from typing import Iterator

import torch
import torch.nn.functional as F
from torch import nn

from model.nets import get_net
from registry import register_method
from utils.diffaugment import DiffAugmentParams, diff_augment_official_siamese
from utils.profiling import nvtx_range

from .base import BaseDistiller
from .common import init_syn_from_real, real_batch_per_class
from .gradient_matching import SiameseDiffAugment


def _attention(features: torch.Tensor) -> torch.Tensor:
    """DataDAM spatial attention: L2-normalized channel-summed absolute map."""
    if features.ndim != 4:
        raise ValueError(f"DataDAM attention expects [B,C,H,W], got {tuple(features.shape)}")
    maps = features.abs().sum(dim=1)
    return F.normalize(maps.flatten(start_dim=1), p=2.0, dim=1)


def _balanced_mean_error(
    real: torch.Tensor,
    synthetic: torch.Tensor,
    num_classes: int,
    real_per_class: int,
    ipc: int,
) -> torch.Tensor:
    real_means = real.reshape(num_classes, real_per_class, -1).mean(dim=1)
    synthetic_means = synthetic.reshape(num_classes, ipc, -1).mean(dim=1)
    return (real_means - synthetic_means).pow(2).sum()


@contextmanager
def _record_relu_features(net: nn.Module) -> Iterator[list[torch.Tensor]]:
    if not hasattr(net, "features"):
        raise ValueError("DataDAM requires a network that exposes convolutional features")
    base = net.features
    modules = [module for module in base.modules() if isinstance(module, nn.ReLU)]
    if not modules:
        raise ValueError("DataDAM requires a model with ReLU feature blocks")
    activations: list[torch.Tensor] = []
    hooks = [
        module.register_forward_hook(
            lambda _module, _inputs, output: activations.append(output.clone())
        )
        for module in modules
    ]
    try:
        yield activations
    finally:
        for hook in hooks:
            hook.remove()


class DataDAMDistiller(BaseDistiller):
    """Original attention-map and output matching loop from DataDAM."""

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
        self.augment = SiameseDiffAugment(
            str(self.cfg["dsa_strategy"]),
            int(self.cfg["dsa_pad"]),
            self.generator,
        )

    def _new_network(self) -> nn.Module:
        net = get_net(
            self.cfg["model"], self.channel, self.num_classes, self.im_size
        ).to(self.device).train()
        net.requires_grad_(False)
        return net

    def _batches(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        real_by_class,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        real_batches = []
        synthetic_batches = []
        for class_idx in range(self.num_classes):
            real = real_by_class[class_idx].to(self.device)
            synthetic = images[labels == class_idx]
            real_aug, synthetic_aug = self._augment_pair(real, synthetic)
            real_batches.append(real_aug)
            synthetic_batches.append(synthetic_aug)
        return torch.cat(real_batches), torch.cat(synthetic_batches)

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

    def _loss(
        self,
        net: nn.Module,
        real_images: torch.Tensor,
        synthetic_images: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with _record_relu_features(net) as real_activations:
            real_logits = net(real_images).detach()
        with _record_relu_features(net) as synthetic_activations:
            synthetic_logits = net(synthetic_images)

        if len(real_activations) != len(synthetic_activations):
            raise RuntimeError("DataDAM real/synthetic activation hook count mismatch")
        real_per_class = int(self.dcfg["batch_real_per_class"])
        attention_loss = synthetic_images.new_zeros(())
        for real_features, synthetic_features in zip(
            real_activations[:-1], synthetic_activations[:-1]
        ):
            attention_loss = attention_loss + 100.0 * _balanced_mean_error(
                _attention(real_features.detach()),
                _attention(synthetic_features),
                self.num_classes,
                real_per_class,
                self.ipc,
            )
        output_loss = (
            100.0
            * float(self.cfg["task_balance"])
            * _balanced_mean_error(
                real_logits,
                synthetic_logits,
                self.num_classes,
                real_per_class,
                self.ipc,
            )
        )
        return attention_loss + output_loss, attention_loss, output_loss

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
        # DDP：初始化完成后按 rank 分流真实数据采样与增广（rank0 保持原随机流）。
        self._shard_generator(self.generator)
        # 只进 history 的标量延迟物化：每 iteration 存 detach 张量，打印点单次同步，
        # 循环结束后一次性取回并重建 history（数值与原实现逐位一致）。
        loss_records = []
        attention_records = []
        output_records = []
        for iteration in range(1, int(self.dcfg["iterations"]) + 1):
            real_by_class = real_batch_per_class(
                self.dst_train,
                self.num_classes,
                int(self.dcfg["batch_real_per_class"]),
                generator=self.generator,
                device=self.device,
            )
            net = self._new_network()
            optimizer.zero_grad(set_to_none=True)
            with nvtx_range(f"{self.method_name}.loss"), self._autocast():
                real_images, synthetic_images = self._batches(
                    images, labels, real_by_class)
                loss, attention_loss, output_loss = self._loss(
                    net, real_images, synthetic_images)
            with nvtx_range(f"{self.method_name}.backward"):
                loss.backward()
            self._opt_step(optimizer)
            self._clamp_images(images)

            loss_record = loss.detach()
            attention_record = attention_loss.detach()
            output_record = output_loss.detach()
            loss_records.append(loss_record)
            attention_records.append(attention_record)
            output_records.append(output_record)
            if self._is_main and (
                iteration == 1 or iteration % int(self.dcfg["log_interval"]) == 0
            ):
                loss_value, attention_value, output_value = torch.stack(
                    [loss_record, attention_record, output_record]).cpu().tolist()
                print(
                    f"[datadam {iteration}/{self.dcfg['iterations']}] "
                    f"loss={loss_value:.4f} attention={attention_value:.4f} "
                    f"output={output_value:.4f}"
                )

        loss_values = torch.stack(loss_records).cpu().tolist()
        attention_values = torch.stack(attention_records).cpu().tolist()
        output_values = torch.stack(output_records).cpu().tolist()
        history = [
            {
                "iter": iteration,
                "loss": loss_value,
                "attention": attention_value,
                "output": output_value,
            }
            for iteration, (loss_value, attention_value, output_value) in enumerate(
                zip(loss_values, attention_values, output_values), start=1)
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


@register_method("datadam", "distiller")
class DATADAM(DataDAMDistiller):
    """Registered DataDAM entrypoint."""
