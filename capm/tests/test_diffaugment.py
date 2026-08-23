"""DiffAugment 预采样 token 路径的逐位一致性。"""

import pytest
import torch

from utils.diffaugment import (
    DiffAugmentParams,
    diff_augment_official,
    sample_augment_token,
)


@pytest.mark.parametrize(
    "strategy", ["color_crop_cutout_flip_scale_rotate", "crop", "color", "scale_rotate"]
)
def test_presampled_token_matches_internal_sampling(strategy):
    """sample_augment_token + token= 必须与两次调用各自内部采样逐位一致。"""
    params = DiffAugmentParams()
    for seed in (0, 1, 12345):
        x = torch.randn(8, 3, 32, 32, generator=torch.Generator().manual_seed(seed))
        reference = diff_augment_official(x, strategy, seed=seed, params=params)
        token = sample_augment_token(strategy, seed, params, x.device)
        presampled = diff_augment_official(
            x, strategy, seed=seed, params=params, token=token
        )
        assert token is not None
        assert torch.equal(presampled, reference)


def test_presampled_token_matches_internal_sampling_cuda():
    if not torch.cuda.is_available():
        pytest.skip("需要 GPU")
    params = DiffAugmentParams()
    strategy = "color_crop_cutout_flip_scale_rotate"
    x = torch.randn(8, 3, 32, 32, device="cuda")
    for seed in (0, 7, 99999):
        reference = diff_augment_official(x, strategy, seed=seed, params=params)
        token = sample_augment_token(strategy, seed, params, x.device)
        presampled = diff_augment_official(
            x, strategy, seed=seed, params=params, token=token
        )
        assert torch.equal(presampled, reference)
