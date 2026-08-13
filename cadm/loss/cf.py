"""Characteristic-function discrepancy inspired by ImageBindDC/NCFM."""

from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F

from base import BaseLoss
from registry import LOSS


def _real_part(x: torch.Tensor) -> torch.Tensor:
    return torch.cos(x).mean(dim=1)


def _imag_part(x: torch.Tensor) -> torch.Tensor:
    return torch.sin(x).mean(dim=1)


def cf_discrepancy(real: torch.Tensor, syn: torch.Tensor, *,
                   num_freqs: int = 256, alpha: float = 0.5, beta: float = 0.5,
                   freq_scale: float = 1.0,
                   generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Characteristic-function distance between two feature sets.

    Real and synthetic features are L2-normalized before comparison.  The
    random frequencies are sampled on the active device each call, matching
    the lightweight ImageBindDC implementation style.
    """
    if real.dim() == 1:
        real = real.unsqueeze(0)
    if syn.dim() == 1:
        syn = syn.unsqueeze(0)
    real = F.normalize(real, dim=1)
    syn = F.normalize(syn, dim=1)
    freqs = torch.randn(num_freqs, real.shape[1], device=real.device, generator=generator)
    freqs = freqs * freq_scale

    proj_real = freqs @ real.T
    proj_syn = freqs @ syn.T
    r_real, i_real = _real_part(proj_real), _imag_part(proj_real)
    r_syn, i_syn = _real_part(proj_syn), _imag_part(proj_syn)
    amp_real = torch.sqrt(r_real.pow(2) + i_real.pow(2))
    amp_syn = torch.sqrt(r_syn.pow(2) + i_syn.pow(2))

    amp = (amp_real - amp_syn).pow(2)
    phase = 2 * (amp_real * amp_syn - r_real * r_syn - i_real * i_syn)
    return torch.sqrt(alpha * amp + beta * phase.clamp(min=1e-12)).mean()


@LOSS.register("cf")
class CFLoss(nn.Module):
    """nn.Module wrapper for characteristic-function discrepancy."""

    def __init__(self, num_freqs: int = 256, alpha: float = 0.5,
                 beta: float = 0.5, freq_scale: float = 1.0, scale: float = 300.0):
        super().__init__()
        self.num_freqs = int(num_freqs)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.freq_scale = float(freq_scale)
        self.scale = float(scale)

    def forward(self, real: torch.Tensor, syn: torch.Tensor) -> torch.Tensor:
        return self.scale * cf_discrepancy(
            real, syn, num_freqs=self.num_freqs, alpha=self.alpha,
            beta=self.beta, freq_scale=self.freq_scale)


@LOSS.register("cf_cos_loss")
class CFCosLoss(BaseLoss):
    """ImageBindDC-compatible naming wrapper around CFLoss."""

    def __init__(self, num_freqs: int = 256, alpha_for_loss: float = 0.5,
                 beta_for_loss: float = 0.5, scale: float = 300.0, **kwargs):
        super().__init__()
        self.loss = CFLoss(
            num_freqs=num_freqs,
            alpha=alpha_for_loss,
            beta=beta_for_loss,
            scale=scale,
        )

    def forward(self, real: torch.Tensor, syn: torch.Tensor) -> torch.Tensor:
        return self.loss(real, syn)
