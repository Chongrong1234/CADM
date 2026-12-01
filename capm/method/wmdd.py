"""WMDD: Dataset Distillation via the Wasserstein Metric."""

import json
from dataclasses import dataclass
from typing import List

import torch
import torch.nn.functional as F
from torch import nn

from model.embedder_pool import EmbedderPool
from registry import register_method
from utils.profiling import nvtx_range

from .base import BaseDistiller
from .common import class_tensor_cache, init_syn_from_real


@dataclass(frozen=True)
class BatchNormTarget:
    mean: torch.Tensor
    variance: torch.Tensor


class BatchNormInputCollector:
    """Capture the input activation of every BatchNorm2d layer in forward order."""

    def __init__(self, net: nn.Module):
        self.values: List[torch.Tensor] = []
        self._hooks = [
            module.register_forward_hook(self._record)
            for module in net.modules()
            if isinstance(module, nn.BatchNorm2d)
        ]

    def _record(self, _module, inputs, _output):
        self.values.append(inputs[0])

    def clear(self) -> None:
        self.values.clear()

    def close(self) -> None:
        for hook in self._hooks:
            hook.remove()


def _farthest_point_initialization(
    features: torch.Tensor,
    support_count: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """Choose distinct support points before the Wasserstein barycenter updates."""
    if support_count > features.shape[0]:
        raise ValueError("WMDD 的 ipc 不能超过每类真实样本数")
    first = int(torch.randint(features.shape[0], (), generator=generator))
    selected = [first]
    closest = torch.cdist(features, features[first:first + 1]).square().squeeze(1)
    for _ in range(1, support_count):
        index = int(closest.argmax())
        selected.append(index)
        closest = torch.minimum(
            closest,
            torch.cdist(features, features[index:index + 1]).square().squeeze(1),
        )
    return features[selected].clone()


def wasserstein_barycenter(
    features: torch.Tensor,
    support_count: int,
    iterations: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """Compute the uniform free-support barycenter used by WMDD for one class."""
    if features.ndim != 2:
        raise ValueError("WMDD 特征必须是二维张量")
    if iterations <= 0:
        raise ValueError("barycenter_iterations 必须为正数")

    centers = _farthest_point_initialization(features, support_count, generator)
    for _ in range(iterations):
        assignment = torch.cdist(features, centers).square().argmin(dim=1)
        counts = torch.bincount(assignment, minlength=support_count)
        if torch.any(counts == 0):
            raise RuntimeError("Wasserstein barycenter 出现空 support")
        centers = torch.zeros_like(centers)
        centers.index_add_(0, assignment, features)
        centers = centers / counts.unsqueeze(1)
    return centers


class WMDDDistiller(BaseDistiller):
    """Match a pretrained teacher's class barycenters and class-specific BN moments."""

    def __init__(self, args, dst_train, dst_test, device, dist_ctx=None):
        super().__init__(args, dst_train, dst_test, device, dist_ctx=dist_ctx)
        info = self.cfg["dataset_info"]
        self.channel = int(info["channel"])
        self.num_classes = int(info["num_classes"])
        self.im_size = tuple(info["im_size"])
        self.ipc = int(self.cfg["ipc"])
        self.dcfg = self.cfg["distill"]
        self.generator = torch.Generator().manual_seed(int(self.cfg.get("seed", 0)))
        teacher_cfg = self.cfg["teacher"]
        self.teacher_pool = EmbedderPool(
            [self.cfg["model"]],
            [int(teacher_cfg["checkpoint_epoch"])],
            teacher_cfg["checkpoint_dir"],
            self.cfg["dataset"],
            self.channel,
            self.num_classes,
            self.im_size,
            device,
        )
        self.teacher = self.teacher_pool.get((0, 0))
        self.targets = torch.as_tensor(dst_train.targets)
        self.batchnorm_weight = float(self.cfg["batchnorm_weight"])
        if self.batchnorm_weight < 0:
            raise ValueError("batchnorm_weight must be non-negative")
        self.use_batchnorm_matching = self.batchnorm_weight > 0
        if self.use_batchnorm_matching and not any(
            isinstance(module, nn.BatchNorm2d) for module in self.teacher.modules()
        ):
            raise ValueError(
                "WMDD batchnorm_weight is positive, but the teacher has no BatchNorm2d layers"
            )

    def _class_images(self, class_idx: int) -> torch.Tensor:
        return class_tensor_cache(
            self.dst_train, self.num_classes, device=self.device)[class_idx]

    @staticmethod
    def _accumulate_moments(
        accumulators,
        activations: List[torch.Tensor],
    ):
        if len(accumulators) != len(activations):
            raise RuntimeError("BatchNorm 层数在特征预计算中发生变化")
        for index, activation in enumerate(activations):
            if activation.ndim != 4:
                raise ValueError("WMDD 仅支持 BatchNorm2d 的四维输入")
            reduced = activation.detach()
            count = reduced.shape[0] * reduced.shape[2] * reduced.shape[3]
            channel_sum = reduced.sum(dim=(0, 2, 3))
            channel_square_sum = reduced.square().sum(dim=(0, 2, 3))
            total_sum, total_square_sum, total_count = accumulators[index]
            accumulators[index] = (
                total_sum + channel_sum,
                total_square_sum + channel_square_sum,
                total_count + count,
            )

    def _precompute_targets(
        self,
    ) -> tuple[torch.Tensor, list[list[BatchNormTarget]]]:
        teacher_cfg = self.cfg["teacher"]
        batch_size = int(teacher_cfg["feature_batch_size"])
        if batch_size <= 0:
            raise ValueError("teacher.feature_batch_size 必须为正数")

        collector = (
            BatchNormInputCollector(self.teacher)
            if self.use_batchnorm_matching
            else None
        )
        barycenters = []
        batchnorm_targets: list[list[BatchNormTarget]] = []
        try:
            for class_idx in range(self.num_classes):
                class_images = self._class_images(class_idx)
                feature_batches = []
                moments = None
                for start in range(0, class_images.shape[0], batch_size):
                    batch = class_images[start:start + batch_size].to(self.device)
                    if collector is not None:
                        collector.clear()
                    with torch.no_grad():
                        features = EmbedderPool.forward_embed(self.teacher, batch)
                    feature_batches.append(features)
                    if collector is not None and moments is None:
                        moments = [
                            (
                                torch.zeros(
                                    activation.shape[1],
                                    device=self.device,
                                    dtype=activation.dtype,
                                ),
                                torch.zeros(
                                    activation.shape[1],
                                    device=self.device,
                                    dtype=activation.dtype,
                                ),
                                0,
                            )
                            for activation in collector.values
                        ]
                    if collector is not None:
                        self._accumulate_moments(moments, collector.values)

                features = torch.cat(feature_batches, dim=0)
                barycenters.append(
                    wasserstein_barycenter(
                        features,
                        self.ipc,
                        int(teacher_cfg["barycenter_iterations"]),
                        self.generator,
                    )
                )
                targets = []
                if moments is not None:
                    for total_sum, total_square_sum, total_count in moments:
                        mean = total_sum / total_count
                        variance = total_square_sum / total_count - mean.square()
                        targets.append(BatchNormTarget(mean, variance))
                batchnorm_targets.append(targets)
        finally:
            if collector is not None:
                collector.close()

        return torch.stack(barycenters), batchnorm_targets

    @staticmethod
    def _batchnorm_loss(
        activations: List[torch.Tensor],
        targets: list[BatchNormTarget],
        images: torch.Tensor,
    ) -> torch.Tensor:
        if len(activations) != len(targets):
            raise RuntimeError("BatchNorm 目标与当前网络层数不一致")
        if not activations:
            raise RuntimeError("WMDD did not capture BatchNorm activations")

        loss = images.new_zeros(())
        for activation, target in zip(activations, targets):
            mean = activation.mean(dim=(0, 2, 3))
            variance = activation.var(dim=(0, 2, 3), unbiased=False)
            loss = loss + torch.linalg.vector_norm(mean - target.mean)
            loss = loss + torch.linalg.vector_norm(variance - target.variance)
        return loss / len(activations)

    def distill(self):
        barycenters, batchnorm_targets = self._precompute_targets()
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
        image_optimizer = torch.optim.Adam(
            [images],
            lr=float(self.dcfg["image_lr"]),
            betas=tuple(float(beta) for beta in self.dcfg["adam_betas"]),
        )
        collector = (
            BatchNormInputCollector(self.teacher)
            if self.use_batchnorm_matching
            else None
        )
        # DDP：蒸馏循环不再采样真实数据（barycenter / BN 目标已在 _precompute_targets
        # 一次性算好），没有需要分流的真实数据采样流；self.generator 只用于目标计算与
        # 合成数据初始化（都在循环之前完成），各 rank 必须逐位一致，故不分流。
        # 只进 history 的标量延迟物化：每 iteration 存 detach 张量，打印点单次同步，
        # 循环结束后一次性取回并重建 history（数值与原实现逐位一致）。
        loss_records = []
        barycenter_records = []
        batchnorm_records = []
        classification_records = []

        try:
            for iteration in range(1, int(self.dcfg["iterations"]) + 1):
                image_optimizer.zero_grad(set_to_none=True)
                total = images.new_zeros(())
                barycenter_total = images.new_zeros(())
                batchnorm_total = images.new_zeros(())
                classification_total = images.new_zeros(())
                with nvtx_range(f"{self.method_name}.loss"), self._autocast():
                    for class_idx in range(self.num_classes):
                        synthetic = images[labels == class_idx]
                        synthetic_labels = torch.full(
                            (synthetic.shape[0],),
                            class_idx,
                            dtype=torch.long,
                            device=self.device,
                        )
                        if collector is not None:
                            collector.clear()
                        with self.teacher.embedding_recorder:
                            logits = self.teacher(synthetic)
                            features = self.teacher.embedding_recorder.embedding
                        barycenter_loss = torch.linalg.vector_norm(
                            features - barycenters[class_idx]
                        )
                        batchnorm_loss = images.new_zeros(())
                        if self.use_batchnorm_matching:
                            batchnorm_loss = self._batchnorm_loss(
                                collector.values, batchnorm_targets[class_idx], images
                            )
                        classification_loss = F.cross_entropy(logits, synthetic_labels)
                        barycenter_total = barycenter_total + barycenter_loss
                        batchnorm_total = batchnorm_total + batchnorm_loss
                        classification_total = classification_total + classification_loss
                        total = total + (
                            float(self.cfg["barycenter_weight"]) * barycenter_loss
                            + self.batchnorm_weight * batchnorm_loss
                            + float(self.cfg["classification_weight"]) * classification_loss
                        )
                    loss = total / self.num_classes
                with nvtx_range(f"{self.method_name}.backward"):
                    loss.backward()
                self._opt_step(image_optimizer)
                self._clamp_images(images)

                loss_record = loss.detach()
                barycenter_record = (barycenter_total / self.num_classes).detach()
                batchnorm_record = (batchnorm_total / self.num_classes).detach()
                classification_record = (classification_total / self.num_classes).detach()
                loss_records.append(loss_record)
                barycenter_records.append(barycenter_record)
                batchnorm_records.append(batchnorm_record)
                classification_records.append(classification_record)
                if self._is_main and (
                    iteration == 1 or iteration % int(self.dcfg["log_interval"]) == 0
                ):
                    loss_value, barycenter_value, batchnorm_value = torch.stack(
                        [loss_record, barycenter_record, batchnorm_record]).cpu().tolist()
                    print(
                        f"[wmdd {iteration}/{self.dcfg['iterations']}] "
                        f"loss={loss_value:.4f} "
                        f"barycenter={barycenter_value:.4f} "
                        f"batchnorm={batchnorm_value:.4f}"
                    )
        finally:
            if collector is not None:
                collector.close()

        # 循环结束后一次性取回并重建 history（键名、顺序、数值与原实现逐位一致）
        loss_values = torch.stack(loss_records).cpu().tolist()
        barycenter_values = torch.stack(barycenter_records).cpu().tolist()
        batchnorm_values = torch.stack(batchnorm_records).cpu().tolist()
        classification_values = torch.stack(classification_records).cpu().tolist()
        history = [
            {
                "iter": iteration,
                "loss": loss_value,
                "barycenter": barycenter_value,
                "batchnorm": batchnorm_value,
                "classification": classification_value,
            }
            for iteration, (
                loss_value, barycenter_value, batchnorm_value, classification_value
            ) in enumerate(
                zip(loss_values, barycenter_values, batchnorm_values, classification_values),
                start=1,
            )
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


@register_method("wmdd", "distiller")
class WMDD(WMDDDistiller):
    """Registered WMDD entrypoint."""
