"""Strict checkpoint-pool tests."""

import pytest
import torch

from model.embedder_pool import EmbedderPool
from model.nets import get_net


def _write_checkpoint(root, epoch: int) -> None:
    net = get_net("MLP", channel=3, num_classes=2, im_size=(32, 32))
    torch.save(
        {"state_dict": net.state_dict(), "epoch": epoch},
        root / f"MLP_epoch{epoch}.pt",
    )


def test_pool_loads_every_configured_checkpoint(tmp_path):
    root = tmp_path / "Tiny"
    root.mkdir()
    _write_checkpoint(root, 1)
    _write_checkpoint(root, 2)
    pool = EmbedderPool(
        ["MLP"],
        [1, 2],
        str(tmp_path),
        "Tiny",
        channel=3,
        num_classes=2,
        im_size=(32, 32),
        device="cpu",
    )
    assert pool.view_name((0, 0)) == "MLP_epoch1"
    assert pool.view_name((0, 1)) == "MLP_epoch2"
    assert pool.find_view("MLP", 2) == (0, 1)


def test_pool_rejects_missing_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError, match="缺少 checkpoint"):
        EmbedderPool(
            ["MLP"],
            [1],
            str(tmp_path),
            "Tiny",
            channel=3,
            num_classes=2,
            im_size=(32, 32),
            device="cpu",
        )


def test_epoch_view_weights_keep_architectures_equal(tmp_path):
    root = tmp_path / "Tiny"
    root.mkdir()
    _write_checkpoint(root, 1)
    _write_checkpoint(root, 2)
    pool = EmbedderPool(
        ["MLP", "MLP"],
        [1, 2],
        str(tmp_path),
        "Tiny",
        channel=3,
        num_classes=2,
        im_size=(32, 32),
        device="cpu",
    )

    weights = pool.epoch_view_weights(alpha=1.0)
    assert torch.allclose(weights, torch.tensor([1 / 6, 2 / 6, 1 / 6, 2 / 6], dtype=torch.float64))
    assert torch.allclose(weights[:2].sum(), weights[2:].sum())


def test_weighted_view_sampling_rejects_invalid_shape(tmp_path):
    root = tmp_path / "Tiny"
    root.mkdir()
    _write_checkpoint(root, 1)
    pool = EmbedderPool(
        ["MLP"],
        [1],
        str(tmp_path),
        "Tiny",
        channel=3,
        num_classes=2,
        im_size=(32, 32),
        device="cpu",
    )
    with pytest.raises(ValueError, match="shape"):
        pool.sample_views(1, torch.Generator(), weights=torch.ones(2))
