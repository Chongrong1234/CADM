"""RDED paper-protocol retraining utilities.

This module is intentionally separate from :mod:`utils.evaluate`.  The latter
is the common CADM/DM evaluator used for fair cross-method comparisons; RDED's
released code instead retrains a student with teacher soft labels, CutMix,
AdamW, ImageNet normalization, and its own cosine schedule.  Keeping both
entrypoints prevents the two result definitions from being mixed in tables.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from model.rded_observer import RDEDConvNetObserver, load_rded_observer_checkpoint
from utils.profiling import nvtx_range
from utils.rded_io import jpeg_roundtrip as _jpeg_roundtrip


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ShufflePatches(nn.Module):
    """RDED's row/column patch permutation used before random resized crop."""

    def __init__(self, factor: int) -> None:
        super().__init__()
        self.factor = int(factor)
        if self.factor < 1:
            raise ValueError("RDED ShufflePatches factor must be positive")

    @staticmethod
    def _shuffle_axis(image: torch.Tensor, factor: int) -> torch.Tensor:
        width = int(image.shape[-1])
        base = width // factor
        patches = []
        start = 0
        for patch_index in range(factor):
            stop = width if patch_index == factor - 1 else start + base
            patches.append(image[..., start:stop])
            start = stop
        random.shuffle(patches)
        return torch.cat(patches, dim=-1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        image = self._shuffle_axis(image, self.factor)
        image = image.transpose(-2, -1)
        image = self._shuffle_axis(image, self.factor)
        return image.transpose(-2, -1)


class RDEDSyntheticDataset(Dataset):
    """In-memory equivalent of the official saved-JPEG ImageFolder."""

    def __init__(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        *,
        dataset_mean: Sequence[float],
        dataset_std: Sequence[float],
        factor: int,
        input_size: int,
        max_scale_crops: float,
        jpeg_roundtrip: bool,
    ) -> None:
        images = torch.as_tensor(images, dtype=torch.float32).cpu()
        labels = torch.as_tensor(labels, dtype=torch.long).cpu()
        if images.ndim != 4 or labels.ndim != 1 or images.shape[0] != labels.shape[0]:
            raise ValueError("invalid RDED synthetic artifact shapes")
        mean = torch.as_tensor(dataset_mean, dtype=images.dtype).view(1, -1, 1, 1)
        std = torch.as_tensor(dataset_std, dtype=images.dtype).view(1, -1, 1, 1)
        raw = (images * std + mean).clamp(0.0, 1.0)
        if jpeg_roundtrip:
            raw = torch.stack([_jpeg_roundtrip(image) for image in raw])
        # Official ImageFolder construction calls random.shuffle on each
        # class directory before taking IPC files.  All files are retained in
        # our artifact, but reproducing the class-local permutation also
        # preserves Python-RNG consumption for ShufflePatches.
        class_order: list[int] = []
        for class_idx in sorted(torch.unique(labels).tolist()):
            indices = torch.nonzero(labels == int(class_idx)).flatten().tolist()
            random.shuffle(indices)
            class_order.extend(indices)
        order = torch.as_tensor(class_order, dtype=torch.long)
        self.images = raw.index_select(0, order).contiguous()
        self.labels = labels.index_select(0, order).contiguous()
        factor = int(factor)
        if factor < 1:
            raise ValueError("RDED factor must be positive")
        scale_min = 1.0 / factor
        if not scale_min <= float(max_scale_crops) <= 1.0:
            raise ValueError("paper_eval.max_scale_crops must be in [1/factor, 1]")
        self.transform = transforms.Compose(
            [
                ShufflePatches(factor),
                transforms.RandomResizedCrop(
                    size=int(input_size),
                    scale=(scale_min, float(max_scale_crops)),
                    antialias=True,
                ),
                transforms.RandomHorizontalFlip(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

    def __len__(self) -> int:
        return int(self.labels.numel())

    def __getitem__(self, index: int):
        return self.transform(self.images[index]), int(self.labels[index])


class RDEDTestDataset(Dataset):
    """Convert the repository's normalized real test split to RDED inputs."""

    def __init__(self, dataset, *, dataset_mean, dataset_std) -> None:
        self.dataset = dataset
        self.mean = torch.as_tensor(dataset_mean, dtype=torch.float32).view(-1, 1, 1)
        self.std = torch.as_tensor(dataset_std, dtype=torch.float32).view(-1, 1, 1)
        self.rded_mean = torch.as_tensor(IMAGENET_MEAN).view(-1, 1, 1)
        self.rded_std = torch.as_tensor(IMAGENET_STD).view(-1, 1, 1)
        self.bulk_raw = getattr(dataset, "_bulk_raw", None)
        self.bulk_layout = getattr(dataset, "_bulk_layout", None)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        if self.bulk_raw is not None and self.bulk_layout in {"nhwc", "nchw"}:
            raw = torch.as_tensor(self.bulk_raw[index])
            if self.bulk_layout == "nhwc":
                raw = raw.permute(2, 0, 1)
            raw = raw.to(torch.float32).div(255.0)
            label = int(torch.as_tensor(self.dataset.targets)[index])
        else:
            image, label = self.dataset[index]
            image = torch.as_tensor(image, dtype=torch.float32)
            raw = (image * self.std + self.mean).clamp(0.0, 1.0)
        return (raw - self.rded_mean) / self.rded_std, int(label)


def _parameter_groups(model: nn.Module) -> list[dict[str, Any]]:
    """Exact RDED AdamW grouping: matrix weights decay, biases/1-D do not."""
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if "weight" in name and parameter.ndim > 1:
            decay.append(parameter)
        else:
            no_decay.append(parameter)
    if len(list(model.parameters())) != len(decay) + len(no_decay):
        raise RuntimeError("RDED optimizer parameter grouping is incomplete")
    return [{"params": decay}, {"params": no_decay, "weight_decay": 0.0}]


def _rand_bbox(size: torch.Size, lam: float) -> tuple[int, int, int, int]:
    width, height = int(size[2]), int(size[3])
    cut_ratio = math.sqrt(1.0 - float(lam))
    cut_width, cut_height = int(width * cut_ratio), int(height * cut_ratio)
    center_x, center_y = np.random.randint(width), np.random.randint(height)
    x1 = int(np.clip(center_x - cut_width // 2, 0, width))
    y1 = int(np.clip(center_y - cut_height // 2, 0, height))
    x2 = int(np.clip(center_x + cut_width // 2, 0, width))
    y2 = int(np.clip(center_y + cut_height // 2, 0, height))
    return x1, y1, x2, y2


def _cutmix(images: torch.Tensor, alpha: float) -> torch.Tensor:
    if alpha <= 0:
        raise ValueError("RDED CutMix alpha must be positive")
    permutation = torch.randperm(images.shape[0], device=images.device)
    lam = float(np.random.beta(alpha, alpha))
    x1, y1, x2, y2 = _rand_bbox(images.shape, lam)
    images[:, :, x1:x2, y1:y2] = images[permutation, :, x1:x2, y1:y2]
    return images


@dataclass
class RDEDEvaluationResult:
    best_top1: float
    best_epoch: int
    curve: list[dict[str, float]]
    teacher_provenance: dict[str, Any]


@torch.no_grad()
def _validate(
    model: nn.Module,
    loader: DataLoader,
    *,
    device: str,
) -> dict[str, float]:
    model.eval()
    loss_sum = torch.zeros((), dtype=torch.float64, device=device)
    correct_sum = torch.zeros((), dtype=torch.int64, device=device)
    count = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with nvtx_range("rded_paper_eval.test_forward"):
            logits = model(images)
            loss = F.cross_entropy(logits, labels)
        loss_sum += loss.to(torch.float64) * labels.shape[0]
        correct_sum += logits.argmax(1).eq(labels).sum()
        count += int(labels.shape[0])
    return {
        "loss": float(loss_sum) / count,
        "top1": 100.0 * float(correct_sum) / count,
    }


def evaluate_rded_paper_protocol(
    artifact: dict[str, torch.Tensor],
    test_dataset,
    *,
    dataset_mean: Sequence[float],
    dataset_std: Sequence[float],
    num_classes: int,
    im_size: tuple[int, int],
    observer_checkpoint: str,
    observer_state_key: str,
    factor: int,
    epochs: int,
    batch_size: int,
    workers: int,
    adamw_lr: float,
    adamw_weight_decay: float,
    temperature: float,
    cutmix_alpha: float,
    max_scale_crops: float,
    gradient_accumulation_steps: int,
    test_interval: int,
    select_after_fraction: float,
    jpeg_roundtrip: bool,
    device: str,
) -> RDEDEvaluationResult:
    """Retrain/evaluate one RDED artifact under its released CIFAR recipe."""
    if tuple(im_size) != (32, 32):
        raise ValueError("the audited RDED paper evaluator currently supports CIFAR 32x32")
    if min(epochs, batch_size, gradient_accumulation_steps, test_interval) < 1:
        raise ValueError("RDED paper evaluation counts must be positive")
    if not 0.0 <= select_after_fraction < 1.0:
        raise ValueError("select_after_fraction must be in [0,1)")
    if temperature <= 0:
        raise ValueError("RDED distillation temperature must be positive")

    train_dataset = RDEDSyntheticDataset(
        artifact["images"],
        artifact["labels"],
        dataset_mean=dataset_mean,
        dataset_std=dataset_std,
        factor=factor,
        input_size=32,
        max_scale_crops=max_scale_crops,
        jpeg_roundtrip=jpeg_roundtrip,
    )
    eval_dataset = RDEDTestDataset(
        test_dataset,
        dataset_mean=dataset_mean,
        dataset_std=dataset_std,
    )
    # Match the released ordering: construct/load teacher, then initialize the
    # student, and only then construct/iterate data loaders.  This keeps model
    # initialization ahead of any loader base-seed consumption.
    teacher = RDEDConvNetObserver(
        num_classes=num_classes,
        channel=3,
        im_size=im_size,
        depth=3,
        width=128,
    )
    teacher_provenance = load_rded_observer_checkpoint(
        teacher,
        observer_checkpoint,
        state_key=observer_state_key,
    )
    student = RDEDConvNetObserver(
        num_classes=num_classes,
        channel=3,
        im_size=im_size,
        depth=3,
        width=128,
    )
    teacher.requires_grad_(False).eval().to(device)
    student.train().to(device)
    pin_memory = torch.device(device).type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        eval_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=pin_memory,
    )
    optimizer = torch.optim.AdamW(
        _parameter_groups(student),
        lr=adamw_lr,
        betas=(0.9, 0.999),
        weight_decay=adamw_weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (
            0.5 * (1.0 + math.cos(math.pi * step / epochs / 2.0))
            if step <= epochs
            else 0.0
        ),
        last_epoch=-1,
    )
    kl_loss = nn.KLDivLoss(reduction="batchmean")
    curve: list[dict[str, float]] = []
    best_top1, best_epoch = 0.0, -1

    for epoch in range(epochs):
        student.train()
        loss_sum = torch.zeros((), dtype=torch.float64, device=device)
        correct_sum = torch.zeros((), dtype=torch.int64, device=device)
        count = 0
        optimizer.zero_grad(set_to_none=True)
        for batch_index, (images, labels) in enumerate(train_loader):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.no_grad(), nvtx_range("rded_paper_eval.teacher"):
                mixed_images = _cutmix(images, cutmix_alpha)
                train_logits = student(images)
                teacher_probabilities = F.softmax(
                    teacher(mixed_images) / temperature,
                    dim=1,
                )
            with nvtx_range("rded_paper_eval.student"):
                student_log_probabilities = F.log_softmax(
                    student(mixed_images) / temperature,
                    dim=1,
                )
                loss = kl_loss(student_log_probabilities, teacher_probabilities)
                scaled_loss = loss / gradient_accumulation_steps
            with nvtx_range("rded_paper_eval.backward"):
                scaled_loss.backward()
            should_step = batch_index % gradient_accumulation_steps == (
                gradient_accumulation_steps - 1
            )
            if should_step:
                with nvtx_range("rded_paper_eval.optimizer_step"):
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
            loss_sum += scaled_loss.detach().to(torch.float64) * labels.shape[0]
            correct_sum += train_logits.argmax(1).eq(labels).sum()
            count += int(labels.shape[0])

        row: dict[str, float] = {
            "epoch": float(epoch),
            "train_loss": float(loss_sum) / count,
            "train_top1": 100.0 * float(correct_sum) / count,
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        should_test = epoch % test_interval == test_interval - 1 or epoch == epochs - 1
        if should_test and epoch > epochs * select_after_fraction:
            test_stats = _validate(student, test_loader, device=device)
            row["test_loss"] = test_stats["loss"]
            row["test_top1"] = test_stats["top1"]
            if test_stats["top1"] > best_top1:
                best_top1 = test_stats["top1"]
                best_epoch = epoch
        curve.append(row)
        scheduler.step()
        print(
            f"[rded-paper epoch {epoch + 1}/{epochs}] "
            f"train_loss={row['train_loss']:.6f} "
            f"train_top1={row['train_top1']:.2f} "
            f"test_top1={row.get('test_top1', 'NA')}"
        )

    if best_epoch < 0:
        # Short smoke runs can end before the official 80% selection window.
        # Evaluate once so the script remains testable; production 300-epoch
        # runs always take the branch above.
        test_stats = _validate(student, test_loader, device=device)
        curve[-1]["test_loss"] = test_stats["loss"]
        curve[-1]["test_top1"] = test_stats["top1"]
        best_top1, best_epoch = test_stats["top1"], epochs - 1

    return RDEDEvaluationResult(
        best_top1=best_top1,
        best_epoch=best_epoch,
        curve=curve,
        teacher_provenance=teacher_provenance,
    )


__all__ = [
    "RDEDEvaluationResult",
    "RDEDSyntheticDataset",
    "RDEDTestDataset",
    "ShufflePatches",
    "_jpeg_roundtrip",
    "_parameter_groups",
    "evaluate_rded_paper_protocol",
]
