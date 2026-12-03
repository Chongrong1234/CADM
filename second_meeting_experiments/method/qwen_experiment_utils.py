"""Pure helpers for the second-meeting Qwen experiment variants.

The helpers in this module deliberately do not load Qwen or touch the
filesystem.  Keeping ranking and mosaic layout pure makes the two parts that
are easiest to implement incorrectly directly unit-testable.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch


def compose_same_class_mosaics(
    images: torch.Tensor,
    *,
    factor: int,
) -> torch.Tensor:
    """Pack same-class images into RDED's position-major mosaic layout.

    ``images`` is one class only and has shape ``[M * factor**2, C, H, W]``.
    No resize, crop, interpolation, or padding is applied: each source image
    occupies one full ``H x W`` tile in the output.  The input is split into
    ``factor**2`` consecutive blocks, one block per tile position, matching
    official RDED ``mix_images``.  Thus with 40 ranked CIFAR images and
    ``factor=2``, mosaic ``i`` contains ranks ``i, i+10, i+20, i+30``.  Four
    32x32 images become one 64x64 image without losing source pixels.
    """
    if images.ndim != 4:
        raise ValueError(f"mosaic images must be [N,C,H,W], got {tuple(images.shape)}")
    factor = int(factor)
    if factor < 1:
        raise ValueError("mosaic factor must be positive")
    tiles_per_mosaic = factor * factor
    if images.shape[0] == 0 or images.shape[0] % tiles_per_mosaic:
        raise ValueError(
            "same-class mosaic input count must be a positive multiple of "
            f"factor**2={tiles_per_mosaic}, got {images.shape[0]}"
        )
    count, channels, height, width = images.shape
    mosaics = count // tiles_per_mosaic
    return (
        images.reshape(factor, factor, mosaics, channels, height, width)
        .permute(2, 3, 0, 4, 1, 5)
        .reshape(mosaics, channels, factor * height, factor * width)
    )


def ranked_nearest_indices(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    class_centers: torch.Tensor,
    *,
    num_classes: int,
) -> list[torch.Tensor]:
    """Rank dataset indices by distance to their class center.

    Embeddings and centers are expected to be L2-normalized Qwen vectors.
    Squared Euclidean distance is then monotonic with cosine distance, while
    providing deterministic ``torch.argsort(..., stable=True)`` tie handling.
    """
    if embeddings.ndim != 2:
        raise ValueError("embeddings must be a rank-2 tensor")
    labels = torch.as_tensor(labels, dtype=torch.long, device=embeddings.device)
    if labels.ndim != 1 or labels.shape[0] != embeddings.shape[0]:
        raise ValueError("labels must have one entry per embedding")
    expected = (int(num_classes), embeddings.shape[1])
    if tuple(class_centers.shape) != expected:
        raise ValueError(
            f"class centers must have shape {expected}, got {tuple(class_centers.shape)}"
        )

    ranked: list[torch.Tensor] = []
    for class_idx in range(int(num_classes)):
        dataset_indices = torch.nonzero(labels == class_idx).flatten()
        if dataset_indices.numel() == 0:
            raise ValueError(f"class {class_idx} has no samples to rank")
        class_embeddings = embeddings.index_select(0, dataset_indices)
        distances = (class_embeddings - class_centers[class_idx]).square().sum(dim=1)
        order = torch.argsort(distances, stable=True)
        ranked.append(dataset_indices.index_select(0, order).cpu())
    return ranked


def cycle_ranked_indices(
    ranked_indices: Sequence[torch.Tensor],
    *,
    count_per_class: int,
    cycle_size: int,
) -> torch.Tensor:
    """Materialize the teacher-requested nearest-sample initialization.

    The first ``cycle_size`` nearest samples form one deterministic round.  If
    a later experiment asks for more images (for example IPC20 with a ten-item
    round), the same ranked round is repeated rather than silently switching
    to random sampling.  The returned tensor is class-major ``[C, count]``.
    """
    count_per_class = int(count_per_class)
    cycle_size = int(cycle_size)
    if count_per_class < 1:
        raise ValueError("count_per_class must be positive")
    if cycle_size < 1:
        raise ValueError("cycle_size must be positive")
    selected = []
    for class_idx, values in enumerate(ranked_indices):
        values = torch.as_tensor(values, dtype=torch.long).flatten()
        if values.numel() == 0:
            raise ValueError(f"class {class_idx} has no ranked initialization samples")
        round_size = min(cycle_size, int(values.numel()))
        one_round = values[:round_size]
        repeats = math.ceil(count_per_class / round_size)
        selected.append(one_round.repeat(repeats)[:count_per_class])
    return torch.stack(selected)


def images_from_class_major_indices(dataset, indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Load normalized dataset tensors for a ``[classes, ipc]`` index matrix."""
    if indices.ndim != 2:
        raise ValueError("initialization indices must have shape [classes, ipc]")
    num_classes, ipc = indices.shape
    images = []
    labels = []
    for class_idx in range(num_classes):
        for dataset_idx in indices[class_idx]:
            image, label = dataset[int(dataset_idx)]
            if int(label) != class_idx:
                raise RuntimeError(
                    "ranked initialization cache label mismatch: "
                    f"index={int(dataset_idx)} expected={class_idx} actual={int(label)}"
                )
            images.append(image)
            labels.append(class_idx)
    return torch.stack(images), torch.tensor(labels, dtype=torch.long)
