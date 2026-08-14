"""Losses for Cross-Architecture Prototype Matching."""

import torch


def class_mean_loss(features: torch.Tensor, target_mean: torch.Tensor) -> torch.Tensor:
    return (features.mean(dim=0) - target_mean).square().sum()


def nearest_prototype_loss(
    features: torch.Tensor,
    prototypes: torch.Tensor,
) -> torch.Tensor:
    # Each synthetic feature independently selects its nearest real prototype.
    distances = torch.cdist(features, prototypes).square()
    return distances.min(dim=1).values.mean()
