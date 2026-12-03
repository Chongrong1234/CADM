"""Optimal-transport primitives used by the OPTICAL distiller."""

from typing import Sequence

import torch


def multiscale_gaussian_relevance(
    real: torch.Tensor,
    synthetic: torch.Tensor,
    variances: Sequence[float],
) -> torch.Tensor:
    """Return the Gaussian-kernel relevance matrix from OPTICAL Eq. (11)."""
    if real.ndim != 2 or synthetic.ndim != 2:
        raise ValueError("real 与 synthetic 特征必须是二维张量")
    if real.shape[1] != synthetic.shape[1]:
        raise ValueError("real 与 synthetic 特征维度必须一致")
    if not variances:
        raise ValueError("kernel variances 不能为空")

    squared_distances = torch.cdist(real, synthetic).square()
    kernels = []
    for variance in variances:
        variance = float(variance)
        if variance <= 0:
            raise ValueError("kernel variance 必须为正数")
        kernels.append(torch.exp(-squared_distances / (2.0 * variance)))
    return torch.stack(kernels).mean(dim=0)


def sinkhorn_contribution(
    cost: torch.Tensor,
    entropic_regularization: float,
    iterations: int,
) -> torch.Tensor:
    """Approximate OPTICAL's contribution matrix with Eq. (13)--(16)."""
    if cost.ndim != 2:
        raise ValueError("cost 必须是二维矩阵")
    if cost.shape[0] == 0 or cost.shape[1] == 0:
        raise ValueError("cost 的两个维度都必须非空")
    if entropic_regularization <= 0:
        raise ValueError("entropic_regularization 必须为正数")
    if iterations <= 0:
        raise ValueError("sinkhorn iterations 必须为正数")

    real_count, synthetic_count = cost.shape
    transport = torch.exp(-cost / float(entropic_regularization))
    for _ in range(iterations):
        transport = transport * (
            float(synthetic_count) / transport.sum(dim=1, keepdim=True)
        )
        transport = transport * (
            float(real_count) / transport.sum(dim=0, keepdim=True)
        )
    return transport


def optical_dm_loss(
    real: torch.Tensor,
    synthetic: torch.Tensor,
    kernel_variances: Sequence[float],
    entropic_regularization: float,
    sinkhorn_iterations: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """DM objective with OPTICAL's fixed per-step OT contribution assignment."""
    with torch.no_grad():
        relevance = multiscale_gaussian_relevance(
            real.detach(), synthetic.detach(), kernel_variances
        )
        plan = sinkhorn_contribution(
            1.0 - relevance,
            entropic_regularization,
            sinkhorn_iterations,
        )

    synthetic_self = synthetic.mean(dim=0).square().sum()
    cross = (plan * (real.detach() @ synthetic.T)).sum()
    normalizer = real.shape[0] * synthetic.shape[0]
    return synthetic_self - 2.0 * cross / normalizer, plan
