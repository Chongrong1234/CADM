"""Distribution matching primitives shared by DM-family methods."""

from typing import Optional

import torch
import torch.nn.functional as F

from base import BaseLoss
from registry import LOSS

from .cadm import cosine_gram

_EPS = 1e-8


def mean_matching_loss(real: torch.Tensor, syn: torch.Tensor) -> torch.Tensor:
    """Squared mean discrepancy normalized by feature dimension."""
    return ((real.mean(0) - syn.mean(0)) ** 2).sum() / max(1, real.shape[1])


def covariance_mismatch(real: torch.Tensor, syn: torch.Tensor) -> torch.Tensor:
    """Frobenius distance between centered covariance matrices."""
    real_c = real - real.mean(0, keepdim=True)
    syn_c = syn - syn.mean(0, keepdim=True)
    cov_r = real_c.T @ real_c / max(1, real_c.shape[0] - 1)
    cov_s = syn_c.T @ syn_c / max(1, syn_c.shape[0] - 1)
    return ((cov_r - cov_s) ** 2).mean()


def gram_mismatch(real: torch.Tensor, syn: torch.Tensor) -> torch.Tensor:
    """Class/order agnostic cosine-Gram mismatch over batch features."""
    real_n = F.normalize(real - real.mean(0, keepdim=True), dim=1, eps=_EPS)
    syn_n = F.normalize(syn - syn.mean(0, keepdim=True), dim=1, eps=_EPS)
    return ((real_n @ real_n.T).mean() - (syn_n @ syn_n.T).mean()).pow(2)


def polynomial_mmd(real: torch.Tensor, syn: torch.Tensor, degree: int = 2,
                   gamma: Optional[float] = None, coef0: float = 1.0) -> torch.Tensor:
    """Biased polynomial-kernel MMD."""
    gamma = gamma if gamma is not None else 1.0 / max(1, real.shape[1])

    def kernel(x, y):
        return (gamma * (x @ y.T) + coef0).pow(degree)

    return kernel(real, real).mean() + kernel(syn, syn).mean() - 2 * kernel(real, syn).mean()


def rbf_mmd(real: torch.Tensor, syn: torch.Tensor, sigma: Optional[float] = None) -> torch.Tensor:
    """Biased RBF-kernel MMD with median-distance fallback."""
    x = torch.cat([real.detach(), syn.detach()], dim=0)
    if sigma is None:
        with torch.no_grad():
            d = torch.cdist(x, x).flatten()
            sigma = float(d[d > 0].median().clamp(min=1e-3))
    gamma = 1.0 / (2.0 * sigma * sigma)

    def kernel(a, b):
        return torch.exp(-gamma * torch.cdist(a, b).pow(2))

    return kernel(real, real).mean() + kernel(syn, syn).mean() - 2 * kernel(real, syn).mean()


def energy_distance(real: torch.Tensor, syn: torch.Tensor) -> torch.Tensor:
    """Energy distance in feature space."""
    return (2 * torch.cdist(real, syn).mean()
            - torch.cdist(real, real).mean()
            - torch.cdist(syn, syn).mean())


def sliced_wasserstein(real: torch.Tensor, syn: torch.Tensor, projections: int = 32,
                       generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Sliced Wasserstein-2 over random 1-D projections."""
    d = real.shape[1]
    dirs = torch.randn(projections, d, device=real.device, generator=generator)
    dirs = F.normalize(dirs, dim=1, eps=_EPS)
    pr = (real @ dirs.T).sort(dim=0).values
    ps = (syn @ dirs.T).sort(dim=0).values
    n = min(pr.shape[0], ps.shape[0])
    return (pr[:n] - ps[:n]).pow(2).mean()


def class_gram_mismatch(mu_real: torch.Tensor, mu_syn: torch.Tensor) -> torch.Tensor:
    """Cosine-Gram mismatch between class means."""
    return ((cosine_gram(mu_real) - cosine_gram(mu_syn)) ** 2).mean()


@LOSS.register("mean_match_loss")
class MeanMatchLoss(BaseLoss):
    """Factory-compatible wrapper for the shared mean-matching primitive."""

    def forward(self, real: torch.Tensor, syn: torch.Tensor) -> torch.Tensor:
        return mean_matching_loss(real, syn)
