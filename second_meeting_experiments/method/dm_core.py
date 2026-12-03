"""Shared, auditable core for the official DM class-wise matching term.

Callers own network creation and random streams.  This module owns the common
invariant used by plain DM, CAPM's first term, and the Qwen Oracle control:
Siamese-augment a class pair, take frozen-network embeddings, then compare
their feature means with a squared L2 distance.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn


def feature_mean_matching_loss(
    real_features: torch.Tensor,
    synthetic_features: torch.Tensor,
) -> torch.Tensor:
    """Official DM class loss: squared L2 distance between feature means."""
    return (real_features.mean(dim=0) - synthetic_features.mean(dim=0)).square().sum()


def classwise_mean_matching_loss(
    net: nn.Module,
    real_images: torch.Tensor,
    synthetic_images: torch.Tensor,
    *,
    augment_pair: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    embed: Callable[[nn.Module, torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute one Algorithm-1 DM term and return its exact synthetic view."""
    real_augmented, synthetic_augmented = augment_pair(real_images, synthetic_images)
    real_features = embed(net, real_augmented).detach()
    synthetic_features = embed(net, synthetic_augmented)
    return feature_mean_matching_loss(real_features, synthetic_features), synthetic_augmented
