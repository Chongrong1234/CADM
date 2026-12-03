"""HDBSCAN clustering path tests for prototype precompute."""

from pathlib import Path

import pytest
import torch

from model.embedder_pool import EmbedderPool
from model.nets import get_net
from utils.capm_targets import (
    _hdbscan_centers,
    _hdbscan_natural_centers,
    precompute_targets,
)
from torch.utils.data import TensorDataset


def _blobs() -> torch.Tensor:
    torch.manual_seed(0)
    big = torch.randn(200, 4) * 0.05
    small = torch.randn(50, 4) * 0.05 + 5.0
    noise = torch.randn(10, 4) * 5.0
    return torch.cat([big, small, noise])


def test_hdbscan_centers_partitions_all_points():
    features = _blobs()
    n = features.shape[0]
    centers, counts = _hdbscan_centers(
        features,
        num_clusters=2,
        min_cluster_size=20,
        min_samples=5,
    )
    assert centers.shape == (2, 4)
    assert counts.shape == (2,)
    # Recursive bisection covers every point exactly once (no noise dropped).
    assert int(counts.sum()) == n
    assert torch.all(counts > 0)
    # The two true blobs should survive as the cluster centers.
    assert (centers - 0.0).norm(dim=1).min() < 1.0
    assert (centers - 5.0).norm(dim=1).min() < 1.0


def test_hdbscan_centers_raises_when_too_few_clusters():
    # 20 points cannot be bisected into 10 clusters (min splittable size is 8).
    features = torch.randn(20, 4)
    with pytest.raises(ValueError, match="fewer than"):
        _hdbscan_centers(
            features,
            num_clusters=10,
            min_cluster_size=5,
            min_samples=2,
        )


def _pool(tmp_path) -> EmbedderPool:
    checkpoint_root = Path(tmp_path) / "embedders" / "Tiny"
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(7)
    net = get_net("MLP", channel=3, num_classes=2, im_size=(32, 32))
    torch.save({"state_dict": net.state_dict()}, checkpoint_root / "MLP_epoch1.pt")
    return EmbedderPool(
        ["MLP"],
        [1],
        str(Path(tmp_path) / "embedders"),
        "Tiny",
        channel=3,
        num_classes=2,
        im_size=(32, 32),
        device="cpu",
    )


def _clustered_dataset() -> TensorDataset:
    torch.manual_seed(3)
    images = torch.cat(
        [
            torch.randn(40, 3, 32, 32) * 0.1,
            torch.randn(40, 3, 32, 32) * 0.1 + 2.0,
            torch.randn(40, 3, 32, 32) * 0.1 + 4.0,
            torch.randn(40, 3, 32, 32) * 0.1 + 6.0,
        ]
    )
    labels = torch.tensor([0] * 80 + [1] * 80)
    dataset = TensorDataset(images, labels)
    dataset.targets = labels
    return dataset


def test_precompute_targets_hdbscan(tmp_path):
    dataset = _clustered_dataset()
    pool = _pool(tmp_path)
    targets = precompute_targets(
        pool,
        dataset,
        num_classes=2,
        ipc=2,
        batch_size=16,
        kmeans_iterations=3,
        seed=0,
        cache_path=str(tmp_path / "hdbscan_prototypes.pt"),
        dataset_name="Tiny",
        cluster_method="hdbscan",
        hdbscan_min_cluster_size=5,
        hdbscan_min_samples=2,
    )
    kmeans_targets = precompute_targets(
        pool,
        dataset,
        num_classes=2,
        ipc=2,
        batch_size=16,
        kmeans_iterations=3,
        seed=0,
        cache_path=str(tmp_path / "kmeans_prototypes.pt"),
        dataset_name="Tiny",
    )
    assert targets["key"] != kmeans_targets["key"]
    for view_target in targets["views"].values():
        assert view_target["prototypes"].shape[1] == 2
        weights = view_target["prototype_weights"]
        torch.testing.assert_close(weights.sum(dim=1), torch.ones(2))
        assert torch.all(weights > 0)


def test_precompute_targets_rejects_unknown_cluster_method(tmp_path):
    dataset = _clustered_dataset()
    pool = _pool(tmp_path)
    with pytest.raises(ValueError, match="unknown cluster_method"):
        precompute_targets(
            pool,
            dataset,
            num_classes=2,
            ipc=2,
            batch_size=16,
            kmeans_iterations=3,
            seed=0,
            cache_path=str(tmp_path / "bad.pt"),
            dataset_name="Tiny",
            cluster_method="dbscan",
        )


def test_hdbscan_natural_centers_keeps_what_density_finds():
    features = _blobs()
    n = features.shape[0]
    centers, counts = _hdbscan_natural_centers(
        features,
        min_cluster_size=20,
        min_samples=5,
    )
    # No forced cluster count: at least one cluster, every point covered once.
    assert centers.shape[0] >= 1
    assert centers.shape[1] == 4
    assert int(counts.sum()) == n
    assert torch.all(counts > 0)
    # The two dense blobs should dominate the discovered structure.
    assert (centers - 0.0).norm(dim=1).min() < 1.0
    assert (centers - 5.0).norm(dim=1).min() < 1.0


def test_hdbscan_natural_centers_falls_back_to_single_cluster():
    # Uniform noise has no density valley: fall back to one whole-class cluster.
    torch.manual_seed(1)
    features = torch.randn(300, 4)
    centers, counts = _hdbscan_natural_centers(
        features,
        min_cluster_size=200,
        min_samples=5,
    )
    assert centers.shape[0] >= 1
    assert int(counts.sum()) == features.shape[0]


def test_precompute_targets_hdbscan_natural(tmp_path):
    dataset = _clustered_dataset()
    pool = _pool(tmp_path)
    targets = precompute_targets(
        pool,
        dataset,
        num_classes=2,
        ipc=2,
        batch_size=16,
        kmeans_iterations=3,
        seed=0,
        cache_path=str(tmp_path / "hdbscan_natural_prototypes.pt"),
        dataset_name="Tiny",
        cluster_method="hdbscan_natural",
        hdbscan_min_cluster_size=5,
        hdbscan_min_samples=2,
    )
    forced_targets = precompute_targets(
        pool,
        dataset,
        num_classes=2,
        ipc=2,
        batch_size=16,
        kmeans_iterations=3,
        seed=0,
        cache_path=str(tmp_path / "hdbscan_prototypes.pt"),
        dataset_name="Tiny",
        cluster_method="hdbscan",
        hdbscan_min_cluster_size=5,
        hdbscan_min_samples=2,
    )
    assert targets["key"] != forced_targets["key"]
    for view_target in targets["views"].values():
        prototypes = view_target["prototypes"]
        weights = view_target["prototype_weights"]
        medoids = view_target["medoid_indices"]
        assert isinstance(prototypes, list)
        assert len(prototypes) == 2
        for class_idx in range(2):
            # Cluster count is decided by HDBSCAN, not by IPC.
            assert prototypes[class_idx].shape[0] >= 1
            assert prototypes[class_idx].ndim == 2
            torch.testing.assert_close(
                weights[class_idx].sum(), torch.tensor(1.0)
            )
            assert torch.all(weights[class_idx] > 0)
            assert medoids[class_idx].shape[0] == prototypes[class_idx].shape[0]
