"""Precompute per-view normalized real means and independent class prototypes."""

import hashlib
import json
import os
from contextlib import contextmanager
from typing import Iterator

try:  # Linux production; the msvcrt branch keeps local Windows tests importable.
    import fcntl
except ImportError:  # pragma: no cover - exercised only on Windows
    fcntl = None
from typing import Dict

import torch

from dataset import extract_all_images
from model.embedder_pool import EmbedderPool

_NORMALIZATION_EPS = 1e-6
_HDBSCAN_PCA_DIM = 16


@contextmanager
def _locked_cache(path: str) -> Iterator[None]:
    """Serialize cache creation across parallel seed/lambda workers.

    The lock covers the cache existence check, computation and atomic write.
    ``fcntl`` is used on Linux; ``msvcrt`` provides the equivalent one-byte
    advisory lock for Windows test/dev environments.
    """
    lock_path = path + ".lock"
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    flags = os.O_RDWR | os.O_CREAT
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    lock_fd = os.open(lock_path, flags, 0o666)
    lock_file = os.fdopen(lock_fd, "r+b", buffering=0)
    try:
        if fcntl is not None:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        else:  # pragma: no cover - exercised only on Windows
            import msvcrt

            if os.fstat(lock_file.fileno()).st_size == 0:
                lock_file.write(b"0")
            lock_file.seek(0)
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_LOCK, 1)
        yield
    finally:
        if fcntl is not None:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        else:  # pragma: no cover - exercised only on Windows
            import msvcrt

            lock_file.seek(0)
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
        lock_file.close()


def _pool_signature(
    pool: EmbedderPool,
    dataset_name: str,
    num_classes: int,
    ipc: int,
    kmeans_iterations: int,
    seed: int,
    cache_extra: dict | None = None,
    cluster_method: str = "kmeans",
    hdbscan_min_cluster_size: int = 25,
    hdbscan_min_samples: int = 5,
) -> str:
    payload = {
        "format": "independent-prototypes-v3-weighted-prototypes",
        "dataset": dataset_name,
        "cache_extra": cache_extra or {},
        "num_classes": num_classes,
        "ipc": ipc,
        "kmeans_iterations": kmeans_iterations,
        # HDBSCAN never consumes the generator; pin the seed so all pipeline
        # seeds share one cache entry instead of recomputing per seed.
        "kmeans_seed": int(seed) if cluster_method == "kmeans" else 0,
        "archs": pool.arch_names,
        "checkpoint_epochs": pool.checkpoint_epochs,
        "checkpoints": [],
    }
    if cluster_method != "kmeans":
        payload["clustering"] = {
            "method": cluster_method,
            "hdbscan_min_cluster_size": int(hdbscan_min_cluster_size),
            "hdbscan_min_samples": int(hdbscan_min_samples),
            "hdbscan_pca_dim": _HDBSCAN_PCA_DIM,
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
            f"K-means sample count {features.shape[0]} is smaller than clusters {num_clusters}"
        )

    centers = features[
        torch.randperm(features.shape[0], generator=generator)[:num_clusters]
    ].clone()
    for _ in range(iterations):
        distances = torch.cdist(features, centers).square()
        assignments = distances.argmin(dim=1)
        counts = torch.bincount(assignments, minlength=num_clusters)
        if torch.any(counts == 0):
            raise RuntimeError("K-means produced an empty cluster")
        sums = features.new_zeros(num_clusters, features.shape[1])
        sums.index_add_(0, assignments, features)
        centers = sums / counts.unsqueeze(1)
    return centers


def _hdbscan_centers(
    features: torch.Tensor,
    num_clusters: int,
    min_cluster_size: int,
    min_samples: int,
    pca_dim: int = _HDBSCAN_PCA_DIM,
    max_rounds: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Partition all points into exactly ``num_clusters`` clusters via HDBSCAN.

    Deep embedding spaces have no natural density valleys, so a single HDBSCAN
    call returns far fewer clusters than requested. We therefore bisect
    recursively: HDBSCAN (leaf selection) splits the largest splittable
    cluster, noise points rejoin the nearest sub-cluster centroid, and the
    loop continues until ``num_clusters`` clusters exist. Clustering runs on a
    deterministic PCA projection (``pca_dim``) for speed and density contrast;
    centers and counts are always computed in the original feature space.
    """
    import hdbscan
    from sklearn.decomposition import PCA

    n_points = features.shape[0]
    if features.shape[1] > pca_dim:
        reducer = PCA(
            n_components=pca_dim, svd_solver="randomized", random_state=0
        )
        low = torch.from_numpy(reducer.fit_transform(features.numpy())).float()
    else:
        low = features

    clusters = [torch.arange(n_points)]
    mcs_cap = int(min_cluster_size)
    rounds = 0
    while len(clusters) < num_clusters and rounds < max_rounds:
        rounds += 1
        sizes = torch.tensor([c.numel() for c in clusters])
        split_done = False
        for idx in sizes.argsort(descending=True).tolist():
            members = clusters[idx]
            if members.numel() < 8:
                continue
            mcs = max(3, min(mcs_cap, members.numel() // 4))
            labels = hdbscan.HDBSCAN(
                min_cluster_size=mcs,
                min_samples=min(int(min_samples), mcs),
                cluster_selection_method="leaf",
                core_dist_n_jobs=-1,
            ).fit_predict(low[members].numpy())
            labels = torch.from_numpy(labels).long()
            unique = labels[labels >= 0].unique()
            if unique.numel() < 2:
                continue
            sub_centers = torch.stack(
                [low[members][labels == u].mean(dim=0) for u in unique]
            )
            new_clusters = [members[labels == u] for u in unique]
            noise = members[labels < 0]
            if noise.numel() > 0:
                assign = torch.cdist(low[noise], sub_centers).argmin(dim=1)
                for i in range(unique.numel()):
                    new_clusters[i] = torch.cat([new_clusters[i], noise[assign == i]])
            clusters.pop(idx)
            clusters.extend(new_clusters)
            split_done = True
            break
        if not split_done:
            if mcs_cap > 3:
                # No cluster splits at this resolution; lower the density
                # threshold and retry rather than giving up on a blob.
                mcs_cap = max(3, mcs_cap // 2)
                continue
            break
    if len(clusters) < num_clusters:
        raise ValueError(
            f"HDBSCAN recursive bisection reached {len(clusters)} clusters, "
            f"fewer than the required {num_clusters} "
            f"(min_cluster_size={min_cluster_size}, min_samples={min_samples})"
        )
    if len(clusters) > num_clusters:
        # Overshoot: keep the largest clusters, fold the rest into the nearest
        # kept centroid so every point still belongs to exactly one cluster.
        sizes = torch.tensor([c.numel() for c in clusters])
        keep = sizes.argsort(descending=True)[:num_clusters].tolist()
        clusters = [clusters[i] for i in keep]
        kept_mask = torch.zeros(n_points, dtype=torch.bool)
        for c in clusters:
            kept_mask[c] = True
        rest = torch.arange(n_points)[~kept_mask]
        if rest.numel() > 0:
            kept_centers = torch.stack([low[c].mean(dim=0) for c in clusters])
            assign = torch.cdist(low[rest], kept_centers).argmin(dim=1)
            for i in range(len(clusters)):
                clusters[i] = torch.cat([clusters[i], rest[assign == i]])

    centers = features.new_empty(num_clusters, features.shape[1])
    counts = torch.empty(num_clusters, dtype=torch.long)
    for i, members in enumerate(clusters):
        centers[i] = features[members].mean(dim=0)
        counts[i] = members.numel()
    return centers, counts


def _hdbscan_natural_centers(
    features: torch.Tensor,
    min_cluster_size: int,
    min_samples: int,
    pca_dim: int = _HDBSCAN_PCA_DIM,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cluster with a single natural HDBSCAN call; the cluster count is whatever
    the density structure yields (usually far fewer than IPC).

    Noise points rejoin the nearest cluster centroid so every point still
    contributes to a prototype.  When HDBSCAN labels every point as noise, the
    whole class falls back to one cluster centred on the class mean.  Clustering
    runs on the same deterministic PCA projection as ``_hdbscan_centers``;
    centers and counts are computed in the original feature space.
    """
    import hdbscan
    from sklearn.decomposition import PCA

    n_points = features.shape[0]
    if features.shape[1] > pca_dim:
        reducer = PCA(
            n_components=pca_dim, svd_solver="randomized", random_state=0
        )
        low = torch.from_numpy(reducer.fit_transform(features.numpy())).float()
    else:
        low = features

    labels = hdbscan.HDBSCAN(
        min_cluster_size=int(min_cluster_size),
        min_samples=int(min_samples),
        cluster_selection_method="eom",
        core_dist_n_jobs=-1,
    ).fit_predict(low.numpy())
    labels = torch.from_numpy(labels).long()
    unique = labels[labels >= 0].unique()
    clusters = [torch.nonzero(labels == u).flatten() for u in unique.tolist()]
    if len(clusters) == 0:
        # No natural density cluster at this resolution: one cluster per class.
        clusters = [torch.arange(n_points)]
    else:
        noise = torch.nonzero(labels < 0).flatten()
        if noise.numel() > 0:
            sub_centers = torch.stack([low[c].mean(dim=0) for c in clusters])
            assign = torch.cdist(low[noise], sub_centers).argmin(dim=1)
            for i in range(len(clusters)):
                clusters[i] = torch.cat([clusters[i], noise[assign == i]])

    centers = torch.stack([features[c].mean(dim=0) for c in clusters])
    counts = torch.tensor([c.numel() for c in clusters], dtype=torch.long)
    return centers, counts


def _extract_features(
    net,
    dataset,
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    # 直接切片预取好的全量张量，取代 num_workers=0 的逐张 DataLoader 扫描；
    # 批次边界与数据顺序完全一致，特征逐位相同。
    images = extract_all_images(dataset)
    features = []
    with torch.no_grad():
        for start in range(0, images.shape[0], batch_size):
            batch = images[start:start + batch_size].to(device, non_blocking=True)
            embeddings = EmbedderPool.forward_embed(net, batch).cpu()
            features.append(embeddings)
    labels = torch.as_tensor(dataset.targets, dtype=torch.long)
    # 旧实现里 DataLoader 迭代器会从全局 RNG 抽一次 base_seed；补一次同样的
    # 抽取，保证改前改后全局随机流完全一致。
    torch.empty((), dtype=torch.int64).random_()
    return torch.cat(features), labels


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
    cache_extra: dict | None = None,
    cluster_method: str = "kmeans",
    hdbscan_min_cluster_size: int = 25,
    hdbscan_min_samples: int = 5,
) -> Dict:
    """Build or strictly load independent real prototype banks for each view.

    There is deliberately no cross-architecture cluster alignment and no shared
    reference partition here. Each architecture/checkpoint view clusters real
    samples in its own normalized feature space. ``cluster_method`` selects the
    clustering algorithm ("kmeans", "hdbscan", or "hdbscan_natural"); HDBSCAN
    recursively bisects each class into exactly IPC clusters (see
    ``_hdbscan_centers``), so the prototype bank shape matches the K-means
    path, while "hdbscan_natural" lets a single HDBSCAN call decide the
    cluster count per class (see ``_hdbscan_natural_centers``) and stores
    per-class variable-length prototype lists instead of stacked tensors.
    """
    if cluster_method not in ("kmeans", "hdbscan", "hdbscan_natural"):
        raise ValueError(f"unknown cluster_method: {cluster_method}")
    key = _pool_signature(
        pool,
        dataset_name,
        num_classes,
        ipc,
        kmeans_iterations,
        seed,
        cache_extra=cache_extra,
        cluster_method=cluster_method,
        hdbscan_min_cluster_size=hdbscan_min_cluster_size,
        hdbscan_min_samples=hdbscan_min_samples,
    )

    def _load_if_present():
        if not os.path.exists(cache_path):
            return None
        cached = torch.load(cache_path, map_location="cpu", weights_only=True)
        if cached["key"] != key:
            raise ValueError(
                "prototype cache does not match the current checkpoint pool: "
                f"{cache_path}"
            )
        print(f"[precompute] cache hit: {cache_path}")
        return cached

    cached = _load_if_present()
    if cached is not None:
        return cached

    # Re-check after acquiring the lock: another seed/lambda worker may have
    # finished the same deterministic cache while this process was waiting.
    with _locked_cache(cache_path):
        cached = _load_if_present()
        if cached is not None:
            return cached

        generator = torch.Generator().manual_seed(seed)
        views = {}
        for view in pool.views:
            raw_features, labels = _extract_features(
                pool.get(view), dataset, batch_size, pool.device
            )
            feature_mean = raw_features.mean(dim=0)
            feature_std = raw_features.std(dim=0, unbiased=False) + _NORMALIZATION_EPS
            features = (raw_features - feature_mean) / feature_std

            class_means = features.new_empty(num_classes, features.shape[1])
            variable_clusters = cluster_method == "hdbscan_natural"
            if variable_clusters:
                prototypes: list = []
                prototype_weights: list = []
                medoid_indices: list = []
            else:
                prototypes = features.new_empty(num_classes, ipc, features.shape[1])
                prototype_weights = features.new_empty(num_classes, ipc)
                medoid_indices = torch.empty(num_classes, ipc, dtype=torch.long)
            for class_idx in range(num_classes):
                sample_indices = torch.nonzero(labels == class_idx).flatten()
                class_features = features[sample_indices]
                if not variable_clusters and class_features.shape[0] < ipc:
                    raise ValueError(
                        f"class {class_idx} has {class_features.shape[0]} samples, "
                        f"smaller than IPC={ipc}"
                    )
                class_means[class_idx] = class_features.mean(dim=0)
                if cluster_method == "kmeans":
                    centers = _kmeans(class_features, ipc, kmeans_iterations, generator)
                    assignments = torch.cdist(class_features, centers).square().argmin(dim=1)
                    counts = torch.bincount(assignments, minlength=ipc)
                    if torch.any(counts == 0):
                        raise RuntimeError(
                            "K-means prototype assignment produced an empty cluster"
                        )
                elif cluster_method == "hdbscan":
                    centers, counts = _hdbscan_centers(
                        class_features,
                        ipc,
                        hdbscan_min_cluster_size,
                        hdbscan_min_samples,
                    )
                else:
                    centers, counts = _hdbscan_natural_centers(
                        class_features,
                        hdbscan_min_cluster_size,
                        hdbscan_min_samples,
                    )
                nearest = torch.cdist(centers, class_features).square().argmin(dim=1)
                if variable_clusters:
                    medoid_indices.append(sample_indices[nearest])
                    prototypes.append(centers)
                    prototype_weights.append(counts.to(features.dtype) / counts.sum())
                else:
                    medoid_indices[class_idx] = sample_indices[nearest]
                    prototypes[class_idx] = centers
                    prototype_weights[class_idx] = counts.to(features.dtype) / counts.sum()

            views[view] = {
                "feature_mean": feature_mean,
                "feature_std": feature_std,
                "class_means": class_means,
                "prototypes": prototypes,
                "prototype_weights": prototype_weights,
                "medoid_indices": medoid_indices,
            }
            proto_desc = (
                [int(p.shape[0]) for p in prototypes]
                if variable_clusters
                else tuple(prototypes.shape)
            )
            print(
                f"[precompute] {pool.view_name(view)}: "
                f"features={tuple(features.shape)} prototypes={proto_desc}"
            )

        targets = {"key": key, "views": views}
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        tmp_path = cache_path + f".tmp.{os.getpid()}"
        try:
            torch.save(targets, tmp_path)
            os.replace(tmp_path, cache_path)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
        print(f"[precompute] wrote cache: {cache_path}")
        return targets


def move_targets_to_device(targets: dict, device) -> dict:
    """把 targets["views"] 里的张量整体预搬到 device，返回 {view: entry}。

    蒸馏热循环里按 view/class 取 target 时不再逐张量 H2D（每 class×step 曾搬
    feature_mean/std、class_means、prototypes、prototype_weights 共 5 份）。
    只搬这 5 个已知键；medoid_indices 等仅初始化期使用的键保持 CPU 原样。
    固定簇数时 prototypes/prototype_weights 是 [C,K,D]/[C,K] 张量，
    hdbscan_natural 变长时是 per-class 列表，两种结构都支持，值不变。
    """
    moved: dict = {}
    keys = ("feature_mean", "feature_std", "class_means", "prototypes", "prototype_weights")
    for view, target in targets["views"].items():
        entry: dict = {}
        for key in keys:
            value = target.get(key)
            if value is None:
                entry[key] = None
            elif torch.is_tensor(value):
                entry[key] = value.to(device)
            else:  # per-class 变长列表（hdbscan_natural）
                entry[key] = [v.to(device) for v in value]
        moved[view] = entry
    return moved


def _test_centroid_signature(
    pool: EmbedderPool,
    dataset_name: str,
    num_classes: int,
    targets_key: str,
    test_size: int,
) -> str:
    payload = {
        "format": "pool-test-centroids-v1",
        "dataset": dataset_name,
        "num_classes": int(num_classes),
        "test_size": int(test_size),
        "train_targets_key": targets_key,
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


def precompute_test_centroids(
    pool: EmbedderPool,
    dataset,
    targets: Dict,
    num_classes: int,
    batch_size: int,
    cache_path: str,
    dataset_name: str,
) -> Dict:
    """Cache normalized test-set class centroids for every embedding-pool view.

    The centroids use each view's training-set feature mean/std from ``targets``
    so they share the same coordinate system as the train prototypes and the
    synthetic features.  No random network participates in this cache.
    """
    key = _test_centroid_signature(
        pool,
        dataset_name,
        num_classes,
        targets["key"],
        len(dataset),
    )
    if os.path.exists(cache_path):
        cached = torch.load(cache_path, map_location="cpu", weights_only=True)
        if cached.get("key") != key:
            raise ValueError(f"test centroid cache does not match the current pool: {cache_path}")
        print(f"[precompute] test centroid cache hit: {cache_path}")
        return cached

    with _locked_cache(cache_path):
        if os.path.exists(cache_path):
            cached = torch.load(cache_path, map_location="cpu", weights_only=True)
            if cached.get("key") != key:
                raise ValueError(
                    f"test centroid cache does not match the current pool: {cache_path}"
                )
            print(f"[precompute] test centroid cache hit: {cache_path}")
            return cached

        views = {}
        for view in pool.views:
            raw_features, labels = _extract_features(
                pool.get(view),
                dataset,
                batch_size,
                pool.device,
            )
            train_target = targets["views"][view]
            feature_mean = train_target["feature_mean"]
            feature_std = train_target["feature_std"]
            features = (raw_features - feature_mean) / feature_std
            class_means = features.new_empty(num_classes, features.shape[1])
            for class_idx in range(num_classes):
                class_features = features[labels == class_idx]
                if class_features.shape[0] == 0:
                    raise ValueError(
                        f"test set has no samples for class {class_idx} in {dataset_name}"
                    )
                class_means[class_idx] = class_features.mean(dim=0)
            views[view] = {"class_means": class_means}
            print(
                f"[precompute] test centroid {pool.view_name(view)}: "
                f"features={tuple(features.shape)}"
            )

        cached = {
            "key": key,
            "source": "test",
            "views": views,
        }
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        tmp_path = cache_path + f".tmp.{os.getpid()}"
        try:
            torch.save(cached, tmp_path)
            os.replace(tmp_path, cache_path)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
        print(f"[precompute] wrote test centroid cache: {cache_path}")
        return cached
