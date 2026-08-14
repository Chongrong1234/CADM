"""Precompute per-view normalized real means and class prototypes."""

import hashlib
import json
import os
from typing import Dict

import torch
from torch.utils.data import DataLoader

from model.embedder_pool import EmbedderPool, ViewKey

_NORMALIZATION_EPS = 1e-6


def _pool_signature(
    pool: EmbedderPool,
    dataset_name: str,
    num_classes: int,
    ipc: int,
    kmeans_iterations: int,
) -> str:
    payload = {
        "format": "prototype-v2",
        "dataset": dataset_name,
        "num_classes": num_classes,
        "ipc": ipc,
        "kmeans_iterations": kmeans_iterations,
        "archs": pool.arch_names,
        "checkpoint_epochs": pool.checkpoint_epochs,
        "checkpoints": [],
    }
    for view, path in sorted(pool.ckpt_paths.items()):
        stat = os.stat(path)
        payload["checkpoints"].append(
            [view, path, stat.st_size, stat.st_mtime_ns]
        )
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _kmeans(
    features: torch.Tensor,
    num_clusters: int,
    iterations: int,
    generator: torch.Generator,
) -> torch.Tensor:
    if features.shape[0] < num_clusters:
        raise ValueError(
            f"K-means 样本数 {features.shape[0]} 小于聚类中心数 {num_clusters}"
        )

    centers = features[
        torch.randperm(features.shape[0], generator=generator)[:num_clusters]
    ].clone()
    for _ in range(iterations):
        distances = torch.cdist(features, centers).square()
        assignments = distances.argmin(dim=1)
        counts = torch.bincount(assignments, minlength=num_clusters)
        if torch.any(counts == 0):
            raise RuntimeError("K-means 产生空簇")
        sums = features.new_zeros(num_clusters, features.shape[1])
        sums.index_add_(0, assignments, features)
        centers = sums / counts.unsqueeze(1)
    return centers


def _extract_features(
    net,
    dataset,
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    features = []
    labels = []
    with torch.no_grad():
        for images, batch_labels in loader:
            embeddings = EmbedderPool.forward_embed(net, images.to(device)).cpu()
            features.append(embeddings)
            labels.append(torch.as_tensor(batch_labels, dtype=torch.long))
    return torch.cat(features), torch.cat(labels)


def precompute_targets(
    pool: EmbedderPool,
    dataset,
    num_classes: int,
    ipc: int,
    batch_size: int,
    kmeans_iterations: int,
    seed: int,
    cache_path: str,
    dataset_name: str,
) -> Dict:
    """Build or strictly load the real prototype bank."""

    # A target cache is valid only for this exact checkpoint pool and recipe.
    key = _pool_signature(
        pool,
        dataset_name,
        num_classes,
        ipc,
        kmeans_iterations,
    )
    if os.path.exists(cache_path):
        targets = torch.load(cache_path, map_location="cpu", weights_only=True)
        if targets["key"] != key:
            raise ValueError(f"原型缓存与当前 checkpoint 池不匹配：{cache_path}")
        print(f"[precompute] cache hit: {cache_path}")
        return targets

    generator = torch.Generator().manual_seed(seed)
    views: Dict[ViewKey, Dict[str, torch.Tensor]] = {}
    for view in pool.views:
        raw_features, labels = _extract_features(
            pool.get(view),
            dataset,
            batch_size,
            pool.device,
        )
        feature_mean = raw_features.mean(dim=0)
        feature_std = raw_features.std(dim=0, unbiased=False) + _NORMALIZATION_EPS
        # Cluster in the same normalized coordinates used during distillation.
        features = (raw_features - feature_mean) / feature_std

        class_means = features.new_empty(num_classes, features.shape[1])
        prototypes = features.new_empty(num_classes, ipc, features.shape[1])
        medoid_indices = torch.empty(num_classes, ipc, dtype=torch.long)
        for class_idx in range(num_classes):
            sample_indices = torch.nonzero(labels == class_idx).flatten()
            class_features = features[sample_indices]
            if class_features.shape[0] < ipc:
                raise ValueError(
                    f"类别 {class_idx} 只有 {class_features.shape[0]} 个样本，小于 IPC={ipc}"
                )

            centers = _kmeans(
                class_features,
                ipc,
                kmeans_iterations,
                generator,
            )
            class_means[class_idx] = class_features.mean(dim=0)
            prototypes[class_idx] = centers
            nearest = torch.cdist(centers, class_features).square().argmin(dim=1)
            medoid_indices[class_idx] = sample_indices[nearest]

        views[view] = {
            "feature_mean": feature_mean,
            "feature_std": feature_std,
            "class_means": class_means,
            "prototypes": prototypes,
            "medoid_indices": medoid_indices,
        }
        print(
            f"[precompute] {pool.view_name(view)}: "
            f"features={tuple(features.shape)} prototypes={tuple(prototypes.shape)}"
        )

    targets = {"key": key, "views": views}
    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    torch.save(targets, cache_path)
    print(f"[precompute] wrote cache: {cache_path}")
    return targets
