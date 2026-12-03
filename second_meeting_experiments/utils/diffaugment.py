"""DiffAugment variants used by condensation baselines.

The ``official`` function mirrors the DatasetCondensation implementation:
one augmentation family is sampled per call when ``aug_mode='S'``; passing a
seed makes the transform Siamese across two separate calls.
"""

from dataclasses import dataclass
from typing import Callable, Optional

import torch
import torch.nn.functional as F


@dataclass
class DiffAugmentParams:
    aug_mode: str = "S"
    prob_flip: float = 0.5
    ratio_scale: float = 1.2
    ratio_rotate: float = 15.0
    ratio_crop_pad: float = 0.125
    ratio_cutout: float = 0.5
    brightness: float = 1.0
    saturation: float = 2.0
    contrast: float = 0.5


class _SeedStream:
    def __init__(self, seed: Optional[int]):
        self.seed = seed

    @property
    def siamese(self) -> bool:
        return self.seed is not None

    def set(self) -> None:
        if self.seed is None:
            return
        torch.manual_seed(int(self.seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(self.seed))
        self.seed += 1


def _sample_token(tokens: list[str], stream: _SeedStream, device: torch.device) -> str:
    stream.set()
    idx = torch.randint(0, len(tokens), size=(1,), device=device).item()
    return tokens[int(idx)]


def sample_augment_token(
    strategy: str,
    seed: int,
    params: "DiffAugmentParams",
    device: torch.device,
) -> Optional[str]:
    """为同一 seed 的 Siamese 增广对预先采样 token（仅 aug_mode='S'）。

    值与 diff_augment_official 内部逐次调用 _sample_token 完全一致；同一 seed
    采样一次后以 token= 传给各次调用，可省掉重复的 GPU→CPU 同步。
    aug_mode != 'S' 或策略为空时返回 None（调用方内部也不会采样 token）。
    """
    if params.aug_mode != "S":
        return None
    tokens = [token for token in strategy.split("_") if token]
    if not tokens:
        return None
    return _sample_token(tokens, _SeedStream(seed), device)


def _rand_scale(x: torch.Tensor, p: DiffAugmentParams, stream: _SeedStream) -> torch.Tensor:
    ratio = float(p.ratio_scale)
    stream.set()
    sx = torch.rand(x.shape[0], device=x.device) * (ratio - 1.0 / ratio) + 1.0 / ratio
    stream.set()
    sy = torch.rand(x.shape[0], device=x.device) * (ratio - 1.0 / ratio) + 1.0 / ratio
    if stream.siamese:
        sx[:] = sx[0].clone()
        sy[:] = sy[0].clone()
    theta = torch.zeros(x.shape[0], 2, 3, dtype=x.dtype, device=x.device)
    theta[:, 0, 0] = sx
    theta[:, 1, 1] = sy
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, align_corners=False)


def _rand_rotate(x: torch.Tensor, p: DiffAugmentParams, stream: _SeedStream) -> torch.Tensor:
    ratio = float(p.ratio_rotate)
    stream.set()
    theta_angle = (torch.rand(x.shape[0], device=x.device) - 0.5) * 2 * ratio
    theta_angle = theta_angle / 180.0 * torch.pi
    if stream.siamese:
        theta_angle[:] = theta_angle[0].clone()
    theta = torch.zeros(x.shape[0], 2, 3, dtype=x.dtype, device=x.device)
    theta[:, 0, 0] = torch.cos(theta_angle)
    theta[:, 0, 1] = torch.sin(-theta_angle)
    theta[:, 1, 0] = torch.sin(theta_angle)
    theta[:, 1, 1] = torch.cos(theta_angle)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, align_corners=False)


def _rand_flip(x: torch.Tensor, p: DiffAugmentParams, stream: _SeedStream) -> torch.Tensor:
    stream.set()
    randf = torch.rand(x.size(0), 1, 1, 1, dtype=x.dtype, device=x.device)
    if stream.siamese:
        randf[:] = randf[0].clone()
    return torch.where(randf < float(p.prob_flip), x.flip(3), x)


def _rand_brightness(x: torch.Tensor, p: DiffAugmentParams, stream: _SeedStream) -> torch.Tensor:
    stream.set()
    randb = torch.rand(x.size(0), 1, 1, 1, dtype=x.dtype, device=x.device)
    if stream.siamese:
        randb[:] = randb[0].clone()
    return x + (randb - 0.5) * float(p.brightness)


def _rand_saturation(x: torch.Tensor, p: DiffAugmentParams, stream: _SeedStream) -> torch.Tensor:
    mean = x.mean(dim=1, keepdim=True)
    stream.set()
    rands = torch.rand(x.size(0), 1, 1, 1, dtype=x.dtype, device=x.device)
    if stream.siamese:
        rands[:] = rands[0].clone()
    return (x - mean) * (rands * float(p.saturation)) + mean


def _rand_contrast(x: torch.Tensor, p: DiffAugmentParams, stream: _SeedStream) -> torch.Tensor:
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    stream.set()
    randc = torch.rand(x.size(0), 1, 1, 1, dtype=x.dtype, device=x.device)
    if stream.siamese:
        randc[:] = randc[0].clone()
    return (x - mean) * (randc + float(p.contrast)) + mean


def _rand_crop(x: torch.Tensor, p: DiffAugmentParams, stream: _SeedStream) -> torch.Tensor:
    shift_x = int(x.size(2) * float(p.ratio_crop_pad) + 0.5)
    shift_y = int(x.size(3) * float(p.ratio_crop_pad) + 0.5)
    stream.set()
    tx = torch.randint(-shift_x, shift_x + 1, size=(x.size(0), 1, 1), device=x.device)
    stream.set()
    ty = torch.randint(-shift_y, shift_y + 1, size=(x.size(0), 1, 1), device=x.device)
    if stream.siamese:
        tx[:] = tx[0].clone()
        ty[:] = ty[0].clone()
    grid_batch, grid_x, grid_y = torch.meshgrid(
        torch.arange(x.size(0), dtype=torch.long, device=x.device),
        torch.arange(x.size(2), dtype=torch.long, device=x.device),
        torch.arange(x.size(3), dtype=torch.long, device=x.device),
        indexing="ij",
    )
    grid_x = torch.clamp(grid_x + tx + 1, 0, x.size(2) + 1)
    grid_y = torch.clamp(grid_y + ty + 1, 0, x.size(3) + 1)
    x_pad = F.pad(x, [1, 1, 1, 1, 0, 0, 0, 0])
    return x_pad.permute(0, 2, 3, 1).contiguous()[grid_batch, grid_x, grid_y].permute(0, 3, 1, 2)


def _rand_cutout(x: torch.Tensor, p: DiffAugmentParams, stream: _SeedStream) -> torch.Tensor:
    cut_h = int(x.size(2) * float(p.ratio_cutout) + 0.5)
    cut_w = int(x.size(3) * float(p.ratio_cutout) + 0.5)
    stream.set()
    off_x = torch.randint(0, x.size(2) + (1 - cut_h % 2), size=(x.size(0), 1, 1), device=x.device)
    stream.set()
    off_y = torch.randint(0, x.size(3) + (1 - cut_w % 2), size=(x.size(0), 1, 1), device=x.device)
    if stream.siamese:
        # clone() 打断自重叠写：CPU 上 TensorIterator 拒绝别名拷贝（GPU 上原为未定义行为）。
        off_x[:] = off_x[0].clone()
        off_y[:] = off_y[0].clone()
    grid_batch, grid_x, grid_y = torch.meshgrid(
        torch.arange(x.size(0), dtype=torch.long, device=x.device),
        torch.arange(cut_h, dtype=torch.long, device=x.device),
        torch.arange(cut_w, dtype=torch.long, device=x.device),
        indexing="ij",
    )
    grid_x = torch.clamp(grid_x + off_x - cut_h // 2, min=0, max=x.size(2) - 1)
    grid_y = torch.clamp(grid_y + off_y - cut_w // 2, min=0, max=x.size(3) - 1)
    mask = torch.ones(x.size(0), x.size(2), x.size(3), dtype=x.dtype, device=x.device)
    mask[grid_batch, grid_x, grid_y] = 0
    return x * mask.unsqueeze(1)


AUGMENT_FNS: dict[str, list[Callable[[torch.Tensor, DiffAugmentParams, _SeedStream], torch.Tensor]]] = {
    "color": [_rand_brightness, _rand_saturation, _rand_contrast],
    "crop": [_rand_crop],
    "cutout": [_rand_cutout],
    "flip": [_rand_flip],
    "scale": [_rand_scale],
    "rotate": [_rand_rotate],
}


def diff_augment_official(
    x: torch.Tensor,
    strategy: str,
    *,
    seed: Optional[int] = None,
    params: Optional[DiffAugmentParams] = None,
    token: Optional[str] = None,
) -> torch.Tensor:
    if strategy in {"", "none", "None"}:
        return x
    params = params or DiffAugmentParams()
    tokens = [t for t in strategy.split("_") if t]
    if not tokens:
        return x
    unknown = set(tokens) - set(AUGMENT_FNS)
    if unknown:
        raise ValueError(f"Unknown DiffAugment tokens: {sorted(unknown)}")

    stream = _SeedStream(seed)
    if params.aug_mode == "S":
        if token is None:
            tokens = [_sample_token(tokens, stream, x.device)]
        else:
            # 与 _sample_token 内部的 set() 对齐，保持全局 RNG 流逐位一致。
            stream.set()
            tokens = [token]
    elif params.aug_mode != "M":
        raise ValueError(f"Unknown DiffAugment mode: {params.aug_mode}")

    out = x
    for token in tokens:
        for fn in AUGMENT_FNS[token]:
            out = fn(out, params, stream)
    return out.contiguous()


def diff_augment_official_siamese(
    real: torch.Tensor,
    synthetic: torch.Tensor,
    strategy: str,
    generator: torch.Generator,
    *,
    params: Optional[DiffAugmentParams] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply official DiffAugment with one shared random seed to real/synthetic."""
    params = params or DiffAugmentParams()
    seed = int(torch.randint(0, 100000, (), generator=generator))
    # 同一 seed 的两次调用 token 必然相同，只采样一次，省一次 GPU→CPU 同步。
    token = sample_augment_token(strategy, seed, params, real.device)
    return (
        diff_augment_official(real, strategy, seed=seed, params=params, token=token),
        diff_augment_official(synthetic, strategy, seed=seed, params=params, token=token),
    )
