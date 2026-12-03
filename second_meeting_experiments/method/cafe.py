"""CAFE: Learning to Condense Dataset by Aligning Features.

算法复刻官方实现（https://github.com/kaiwang960112/CAFE, distill.py）：
- 分层特征对齐：每个卷积块 ReLU 输出 + 末端池化输出（官方 f1..f4），
  类均值 MSE(sum)，层权重 [0.1, ..., 1.0, 1.0]（官方 first..fourth_weight 默认值）；
- 判别损失：仅末层，合成类中心与真实类中心的 MSE(sum)，加上
  beta * CE(sum)（真实样本特征与合成类中心的点积作为 logits）；
- 动态双层优化：内层嵌套在外层中——每步更新一次合成图像、随后在合成集上
  训练网络；外层在网络真实精度最近窗口极差 < outer_tolerance 时退出，
  内层在最近窗口极差 > inner_tolerance 时退出（官方 lambda_1/lambda_2）。
"""

import json
from collections import deque
from contextlib import contextmanager
from typing import Iterator, Sequence

import torch
import torch.nn.functional as F
from torch import nn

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

# 官方 distill.py 中 watcher 窗口大小（10）与查询集大小（每类 128 张）为硬编码。
_WATCH_WINDOW = 10
_WATCH_PER_CLASS = 128


@contextmanager
def _record_features(net: nn.Module) -> Iterator[list[torch.Tensor]]:
    """Record block-wise features: each conv block's ReLU output plus the final
    average-pooling output, excluding the classifier (官方 ConvNet 的 f1..f4)。"""
    if not hasattr(net, "get_last_layer"):
        raise ValueError("CAFE requires a network that exposes get_last_layer()")
    last_layer = net.get_last_layer()
    pools = [
        module for module in net.modules()
        if module is not net
        and module is not last_layer
        and isinstance(module, (nn.AvgPool2d, nn.AdaptiveAvgPool2d))
    ]
    if not pools:
        raise ValueError("CAFE requires convolution blocks ending in average pooling")
    blocks = [
        module for module in net.modules()
        if module is not net
        and module is not last_layer
        and isinstance(module, nn.ReLU)
    ]
    if not blocks:
        raise ValueError("CAFE requires convolution blocks ending in average pooling")
    blocks.append(pools[-1])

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

    def __init__(self, args, dst_train, dst_test, device, dist_ctx=None):
        super().__init__(args, dst_train, dst_test, device, dist_ctx=dist_ctx)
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
        # DDP：watch batch 采样与内层合成集增广决定动态双层循环的退出时机，
        # 要求各 rank 逐位一致——多 rank 时改用独立的未分流生成器；
        # 单进程仍复用主生成器交错流，数值与改动前逐位一致。
        if dist_ctx is not None and dist_ctx.world_size > 1:
            self._sync_generator = torch.Generator().manual_seed(
                int(self.cfg.get("seed", 0)))
            self.augment_inner = SiameseDiffAugment(
                str(self.cfg.get("dsa_strategy", "color_crop_cutout_flip_scale_rotate")),
                int(self.cfg.get("dsa_pad", 4)),
                self._sync_generator,
            )
        else:
            self._sync_generator = self.generator
            self.augment_inner = self.augment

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

    def _augment_inner(self, images: torch.Tensor) -> torch.Tensor:
        """官方内层训练在合成图像上施加 DSA（非 Siamese）增强。"""
        if not self.use_dsa:
            return images
        strategy = str(self.cfg.get("dsa_strategy", "color_crop_cutout_flip_scale_rotate"))
        if self.diffaug_impl == "official":
            return diff_augment_official(images, strategy, params=self.official_aug_params)
        if self.diffaug_impl != "local":
            raise ValueError(f"Unknown diffaug_impl: {self.diffaug_impl}")
        # 内层增广走未分流的 augment_inner（official 实现本就走全局 RNG），
        # 保证各 rank 的 student 网络训练输入逐位一致。
        params = self.augment_inner.sample(*images.shape[-2:])
        return self.augment_inner.apply(images, params)

    def _matching_and_discrimination_loss(
        self,
        net: nn.Module,
        images: torch.Tensor,
        labels: torch.Tensor,
        real_by_class,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute CAFE's layer-wise feature alignment and discrimination loss."""
        net.requires_grad_(False)
        real_means = []
        synthetic_means = []
        real_last_features = []
        real_last_labels = []
        for class_idx in range(self.num_classes):
            real = real_by_class[class_idx].to(self.device)
            synthetic = images[labels == class_idx]
            real, synthetic = self._augment_pair(real, synthetic)
            _, real_features = _forward_features(net, real)
            _, syn_features = _forward_features(net, synthetic)
            real_means.append([mean.detach() for mean in _feature_means(real_features)])
            synthetic_means.append(_feature_means(syn_features))
            real_last_features.append(real_features[-1].flatten(start_dim=1).detach())
            real_last_labels.append(torch.full(
                (real.shape[0],), class_idx, dtype=torch.long, device=self.device))

        # 官方层权重：first/second_weight=1.0 作用于靠后的两层，third/fourth=0.1 作用于靠前层。
        num_layers = len(real_means[0])
        layer_weights = [0.1] * (num_layers - 2) + [1.0, 1.0]
        feature_loss = images.new_zeros(())
        for layer_idx, weight in enumerate(layer_weights):
            real_layer = torch.stack([means[layer_idx] for means in real_means])
            syn_layer = torch.stack([means[layer_idx] for means in synthetic_means])
            feature_loss = feature_loss + weight * (real_layer - syn_layer).pow(2).sum()

        # 判别损失（仅末层）：类中心 MSE + beta * 以合成类中心为原型的真实样本 CE(sum)。
        synthetic_centers = torch.stack([means[-1] for means in synthetic_means])
        real_centers = torch.stack([means[-1] for means in real_means])
        logits = torch.cat(real_last_features) @ synthetic_centers.t()
        discrimination_loss = (synthetic_centers - real_centers).pow(2).sum() + float(
            self.cfg["beta"]) * F.cross_entropy(
                logits, torch.cat(real_last_labels), reduction="sum")

        return feature_loss, discrimination_loss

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

    def _watch_batch(self):
        # watch batch 驱动动态双层循环的退出判定，各 rank 必须逐位一致：
        # 走独立的未分流生成器（单进程下 _sync_generator 即 self.generator）。
        return real_batch_per_class(
            self.dst_train,
            self.num_classes,
            _WATCH_PER_CLASS,
            generator=self._sync_generator,
            device=self.device,
        )

    @staticmethod
    def _materialize_scalars(latest_match, latest_discrimination) -> tuple[float, float]:
        """外层循环里只进 history 的两个标量延迟到返回前单次同步取回；
        循环未执行时（latest_match 仍为 0.0）保持原语义。"""
        if not isinstance(latest_match, torch.Tensor):
            return float(latest_match), float(latest_discrimination)
        match_value, discrimination_value = torch.stack(
            [latest_match, latest_discrimination]).cpu().tolist()
        return match_value, discrimination_value

    def _outer_loop(
        self,
        net: nn.Module,
        image_optimizer: torch.optim.Optimizer,
        network_optimizer: torch.optim.Optimizer,
        images: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[float, float, int, int]:
        """官方动态外层：每步更新一次图像（内层嵌套训练网络），
        网络真实精度最近窗口极差 < outer_tolerance 时退出；outer_max_steps 为安全上限。"""
        accuracies = deque(maxlen=int(self.cfg["outer_window"]))
        latest_match = 0.0
        latest_discrimination = 0.0
        inner_steps_total = 0
        for step in range(1, int(self.cfg["outer_max_steps"]) + 1):
            real_by_class = real_batch_per_class(
                self.dst_train,
                self.num_classes,
                int(self.dcfg["batch_real_per_class"]),
                generator=self.generator,
                device=self.device,
            )
            image_optimizer.zero_grad(set_to_none=True)
            with nvtx_range(f"{self.method_name}.loss"), self._autocast():
                matching, discrimination = self._matching_and_discrimination_loss(
                    net, images, labels, real_by_class)
                loss = matching + discrimination
            with nvtx_range(f"{self.method_name}.backward"):
                loss.backward()
            self._opt_step(image_optimizer)
            self._clamp_images(images)
            # 只进 history：先存 detach 张量，本方法返回前单次同步取回
            latest_match = matching.detach()
            latest_discrimination = discrimination.detach()

            accuracies.append(self._network_accuracy(net, self._watch_batch()))
            # 退出判定依赖本地精度窗口：经 _shared_isfinite 对各 rank 取逻辑与
            # （退出=0.0，继续=inf），防止浮点噪声使各 rank 退出时机错位、
            # _opt_step 调用序列不一致而挂死集合通信；单进程即本地判断。
            if self._shared_isfinite(
                0.0
                if len(accuracies) == accuracies.maxlen
                and max(accuracies) - min(accuracies) < float(self.cfg["outer_tolerance"])
                else float("inf")
            ):
                match_value, discrimination_value = self._materialize_scalars(
                    latest_match, latest_discrimination)
                return match_value, discrimination_value, step, inner_steps_total
            inner_steps_total += self._inner_loop(net, network_optimizer, images, labels)
        match_value, discrimination_value = self._materialize_scalars(
            latest_match, latest_discrimination)
        return match_value, discrimination_value, int(self.cfg["outer_max_steps"]), inner_steps_total

    def _inner_loop(
        self,
        net: nn.Module,
        network_optimizer: torch.optim.Optimizer,
        images: torch.Tensor,
        labels: torch.Tensor,
    ) -> int:
        """官方动态内层：在合成集上训练网络，
        真实精度最近窗口极差 > inner_tolerance 时退出；inner_max_steps 为安全上限。"""
        net.requires_grad_(True)
        accuracies = deque(maxlen=_WATCH_WINDOW)
        for step in range(1, int(self.cfg["inner_max_steps"]) + 1):
            network_optimizer.zero_grad(set_to_none=True)
            with nvtx_range(f"{self.method_name}.loss"), self._autocast():
                loss = F.cross_entropy(net(self._augment_inner(images.detach())), labels)
            with nvtx_range(f"{self.method_name}.backward"):
                loss.backward()
            # 内层全部输入（梯度同步后的合成集 + 未分流的增广流）在各 rank 逐位
            # 一致，student 网络天然同步演进，保留本地 step 不做梯度同步。
            network_optimizer.step()

            accuracies.append(self._network_accuracy(net, self._watch_batch()))
            # 同外层：退出判定经各 rank 逻辑与对齐，单进程为本地判断。
            if self._shared_isfinite(
                0.0
                if len(accuracies) == accuracies.maxlen
                and max(accuracies) - min(accuracies) > float(self.cfg["inner_tolerance"])
                else float("inf")
            ):
                return step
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
        # DDP：初始化完成后按 rank 分流真实数据采样（rank0 保持原随机流）；
        # _sync_generator（watch batch / 内层增广）是独立对象，不受分流影响。
        self._shard_generator(self.generator)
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
            matching, discrimination, outer_steps, inner_steps = self._outer_loop(
                net, image_optimizer, network_optimizer, images, labels)
            record = {
                "iter": iteration,
                "loss": matching + discrimination,
                "feature_alignment": matching,
                "discrimination": discrimination,
                "outer_steps": outer_steps,
                "inner_steps": inner_steps,
            }
            history.append(record)
            if self._is_main and (
                iteration == 1 or iteration % int(self.dcfg["log_interval"]) == 0
            ):
                print(
                    f"[{self.method_name} {iteration}/{self.dcfg['iterations']}] "
                    f"loss={record['loss']:.4f} "
                    f"outer={outer_steps} inner={inner_steps}"
                )

        # history 各 rank 都维护，仅 rank0 落盘。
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


@register_method("cafe", "distiller")
class CAFE(CAFEDistiller):
    """CAFE without differentiable augmentation."""


@register_method("cafe_dsa", "distiller")
class CAFEDSA(CAFEDistiller):
    """CAFE with differentiable Siamese augmentation."""

    use_dsa = True
