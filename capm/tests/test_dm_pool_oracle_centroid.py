"""Smoke coverage for the embedding-pool test-centroid DM variant."""

import json

import pytest
import torch

from conftest import make_tiny_dataset
from method.distribution_matching import DMPoolOracleCentroid
from utils.capm_targets import precompute_test_centroids


def test_dm_pool_oracle_centroid_smoke(tmp_path, monkeypatch):
    """Use a tiny fake pool/cache to verify the loss and artifact contract."""
    class FakePool:
        arch_names = ["Fake"]
        checkpoint_epochs = [1]
        views = [(0, 0)]

        def __init__(self, **kwargs):
            pass

        def sample_views(self, count, generator, weights=None):
            return [(0, 0)] * count

        def view_name(self, view):
            return "Fake_epoch1"

        def get(self, view):
            return torch.nn.Identity()

        @staticmethod
        def forward_embed(net, images):
            return images.flatten(1)

    def fake_precompute_targets(**kwargs):
        return {
            "key": "fake-key",
            "views": {
                (0, 0): {
                    "feature_mean": torch.zeros(3 * 32 * 32),
                    "feature_std": torch.ones(3 * 32 * 32),
                }
            },
        }

    def fake_precompute_test_centroids(**kwargs):
        return {
            "key": "fake-test-key",
            "source": "test",
            "views": {
                (0, 0): {"class_means": torch.zeros(2, 3 * 32 * 32)}
            },
        }

    monkeypatch.setattr("method.distribution_matching.EmbedderPool", FakePool)
    monkeypatch.setattr("method.distribution_matching.precompute_targets", fake_precompute_targets)
    monkeypatch.setattr("method.distribution_matching.precompute_test_centroids", fake_precompute_test_centroids)

    cfg = {
        "dataset": "FAKE",
        "seed": 0,
        "ipc": 2,
        "model": "MLP",
        "init": "real",
        "image_momentum": 0.5,
        "dsa": False,
        "diffaug_impl": "official",
        "loss_reduction": "sum",
        "distill": {"iterations": 1, "image_lr": 0.1, "batch_real_per_class": 2, "log_interval": 1},
        "oracle_centroid": {"source": "test", "lambda": 1.0, "loss_reduction": "mean"},
        "diagnostics": {"enabled": True, "interval": 1},
        "pool": {
            "archs": ["Fake"], "checkpoint_epochs": [1], "ckpt_dir": "unused",
            "epoch_weighting": {"mode": "uniform", "alpha": 0.0, "floor": 0.0},
        },
        "precompute": {
            "batch_size": 2, "kmeans_iterations": 1,
            "train_target_cache": str(tmp_path / "train.pt"),
            "test_centroid_cache": str(tmp_path / "test.pt"),
        },
        "dataset_info": {
            "channel": 3,
            "im_size": [32, 32],
            "num_classes": 2,
            "class_names": ["0", "1"],
            "mean": [0.0, 0.0, 0.0],
            "std": [1.0, 1.0, 1.0],
        },
    }
    method = DMPoolOracleCentroid(cfg, make_tiny_dataset(1), make_tiny_dataset(2), device="cpu")
    method.out_dir = tmp_path
    result = method.distill()

    assert result["images"].shape == (4, 3, 32, 32)
    assert result["labels"].tolist() == [0, 0, 1, 1]
    assert float(result["images"].min()) >= 0.0
    assert float(result["images"].max()) <= 1.0
    with open(tmp_path / "history.json", encoding="utf-8") as file:
        history = json.load(file)
    assert set(history[0]) == {"iter", "loss", "l_train", "l_pool_centroid", "views"}
    assert torch.isfinite(torch.tensor(history[0]["loss"]))
    with open(tmp_path / "diagnostics.json", encoding="utf-8") as file:
        diagnostics = json.load(file)
    assert len(diagnostics["records"]) == 1
    assert set(diagnostics["records"][0]) == {
        "iter",
        "dm_grad_norm",
        "oracle_grad_norm",
        "weighted_oracle_grad_norm",
        "grad_cosine",
        "centroid_class_errors",
    }


def test_test_centroid_cache_rejects_signature_mismatch(tmp_path):
    checkpoint = tmp_path / "Fake_epoch1.pt"
    checkpoint.write_bytes(b"checkpoint")

    class FakePool:
        arch_names = ["Fake"]
        checkpoint_epochs = [1]
        ckpt_paths = {(0, 0): str(checkpoint)}

    cache_path = tmp_path / "centroids.pt"
    torch.save({"key": "wrong", "source": "test", "views": {}}, cache_path)

    with pytest.raises(ValueError, match="test centroid cache does not match"):
        precompute_test_centroids(
            pool=FakePool(),
            dataset=make_tiny_dataset(3),
            targets={"key": "train-key", "views": {}},
            num_classes=2,
            batch_size=2,
            cache_path=str(cache_path),
            dataset_name="FAKE",
        )
