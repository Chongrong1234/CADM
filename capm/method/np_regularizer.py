"""Plug-and-play NP (nearest-prototype) regularizer for image-parameterized distillers.

The regularizer mirrors the canonical CAPM NP term exactly: per step it samples
one embedding-pool view per class, embeds the (already augmented) synthetic
images in that view, normalizes in the view's fixed real-data coordinate
system, and matches them to the class prototypes (greedy / nearest / random /
soft_ot). An optional ema_tanh balance caps the NP magnitude relative to the
caller-provided main loss, identical to method/capm.py.

Usage inside any distiller that optimizes synthetic images directly:

    np_reg = NPRegularizer(cfg, pool, targets, device=...)
    for step in ...:
        aug_syn = <caller-augmented synthetic images>
        main_loss = <the method's own loss on aug_syn>
        loss = main_loss + np_reg.loss(aug_syn, syn_labels)
        loss.backward()
        optimizer.step()
        np_reg.finish_step(float(main_loss.detach()))

The caller owns augmentation (so the NP branch sees the same augmented view as
the main branch) and reports the main-loss total (summed over classes, matching
CAPM's dm_total convention) once per step for balancing.
"""

from typing import Dict

import torch

from loss.capm import EmaTanhBalancer, prototype_matching_loss
from model.embedder_pool import EmbedderPool, ViewKey
from utils.capm_targets import _locked_cache, move_targets_to_device, precompute_targets


class NPRegularizer:
    def __init__(
        self,
        cfg: dict,
        pool: EmbedderPool,
        targets: Dict,
        num_classes: int,
        device: str,
    ):
        self.cfg = cfg
        self.pool = pool
        self.targets = targets
        # 蒸馏热循环每 class×step 都要取 target；整体预搬 GPU，避免逐张量 H2D。
        self._targets_gpu = move_targets_to_device(targets, torch.device(device))
        self.num_classes = int(num_classes)
        self.device = torch.device(device)
        self.lambda_np = float(cfg.get("lambda_np", 1.0))
        self.matching = str(cfg.get("prototype_matching", "random"))
        if self.matching not in {"greedy", "nearest", "soft_ot", "random"}:
            raise ValueError(
                "prototype_matching must be 'greedy', 'nearest', 'soft_ot', or 'random'"
            )
        self.ot_epsilon = float(cfg.get("prototype_ot_epsilon", 0.5))
        self.ot_iterations = int(cfg.get("prototype_ot_iterations", 50))
        epoch_weighting_cfg = cfg.get("pool", {}).get("epoch_weighting", {})
        weighting_mode = str(epoch_weighting_cfg.get("mode", "uniform"))
        if weighting_mode == "uniform":
            self.view_sampling_weights = None
        elif weighting_mode == "power":
            self.view_sampling_weights = pool.epoch_view_weights(
                alpha=float(epoch_weighting_cfg.get("alpha", 0.0)),
                floor=float(epoch_weighting_cfg.get("floor", 0.0)),
            )
        else:
            raise ValueError("pool.epoch_weighting.mode must be 'uniform' or 'power'")
        balance_cfg = cfg.get("np_balance", {})
        self.balance_enabled = bool(balance_cfg.get("enabled", False))
        self.ema_decay = float(balance_cfg.get("ema_decay", 0.99))
        self.cap_multiplier = float(balance_cfg.get("cap_multiplier", 3.0))
        self.balance_eps = float(balance_cfg.get("eps", 1e-8))
        seed = int(cfg.get("seed", 0))
        self.view_generator = torch.Generator().manual_seed(seed)
        # Dedicated stream, matching CAPM: random assignment must not disturb
        # the view-sampling stream shared with greedy runs at the same seed.
        self.assignment_generator = torch.Generator().manual_seed(seed + 7919)
        self.balancer = EmaTanhBalancer(
            self.num_classes,
            enabled=self.balance_enabled,
            decay=self.ema_decay,
            cap_multiplier=self.cap_multiplier,
            eps=self.balance_eps,
        )
        self._last_raw_total = 0.0

    # Backward-compatible read views over the shared balancer state.
    @property
    def dm_ema(self) -> float:
        return self.balancer.dm_ema

    @property
    def np_ema(self) -> float:
        return self.balancer.np_ema

    @property
    def np_ema_steps(self) -> int:
        return self.balancer.steps

    def _target(self, view: ViewKey, class_idx: int) -> Dict[str, torch.Tensor]:
        # targets 已在 __init__ 整体预搬到 device；这里只做 GPU 侧索引（零拷贝）。
        target = self._targets_gpu[view]
        prototypes = target["prototypes"][class_idx]
        prototype_weights = target.get("prototype_weights")
        if prototype_weights is None:
            prototype_weights = torch.ones(
                prototypes.shape[0], dtype=prototypes.dtype, device=self.device
            )
        else:
            prototype_weights = prototype_weights[class_idx]
        return {
            "feature_mean": target["feature_mean"],
            "feature_std": target["feature_std"],
            "prototypes": prototypes,
            "prototype_weights": prototype_weights,
        }

    def _balance(self, raw_loss: torch.Tensor) -> torch.Tensor:
        return self.balancer.apply(raw_loss)

    def loss(self, images: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Lambda-weighted (and optionally balanced) NP loss for one step.

        ``images`` must be differentiable synthetic images, already augmented
        by the caller; ``labels`` are their class indices (any ordering).
        """
        views = self.pool.sample_views(
            self.num_classes,
            self.view_generator,
            weights=self.view_sampling_weights,
        )
        total = images.sum() * 0.0
        # device 侧 float64 累加（fp32→fp64 精确、顺序不变，数值与逐 class
        # float() 求和逐位一致），把每 class 一次的 GPU→CPU 同步降为每步一次。
        raw_acc = torch.zeros((), dtype=torch.float64, device=self.device)
        for class_idx, view in enumerate(views):
            class_images = images[labels == class_idx]
            if class_images.shape[0] == 0:
                continue
            target = self._target(view, class_idx)
            features = self.pool.forward_embed(self.pool.get(view), class_images)
            features = (features - target["feature_mean"]) / target["feature_std"]
            raw = prototype_matching_loss(
                self.matching,
                features,
                target["prototypes"],
                prototype_weights=target["prototype_weights"],
                generator=self.assignment_generator,
                ot_epsilon=self.ot_epsilon,
                ot_iterations=self.ot_iterations,
            )
            total = total + self.lambda_np * self._balance(raw)
            raw_acc += raw.detach()
        self._last_raw_total = float(raw_acc)
        return total

    def finish_step(self, main_loss_total: float) -> None:
        """Update the balancing EMAs; call once per optimizer step.

        ``main_loss_total`` must be the main loss summed over classes (CAPM's
        dm_total convention); callers with mean-reduced main losses must
        multiply back by num_classes.
        """
        self.balancer.update(main_loss_total, self._last_raw_total)


def build_np_regularizer(
    np_cfg: dict,
    dataset,
    channel: int,
    num_classes: int,
    im_size,
    device: str,
) -> NPRegularizer:
    """Build an NPRegularizer from an ``np`` config section.

    ``np_cfg`` needs ``pool`` (archs / checkpoint_epochs / ckpt_dir /
    epoch_weighting) and ``precompute`` (batch_size / kmeans_iterations /
    cache_path, plus optional cluster_method / hdbscan_*) sub-sections, the
    matching / lambda / balance options read by NPRegularizer, and
    ``dataset`` / ``seed``. Prototype caches are created under a file lock so
    concurrent seed workers can share them.
    """
    pool_cfg = np_cfg["pool"]
    pool = EmbedderPool(
        archs=pool_cfg["archs"],
        checkpoint_epochs=pool_cfg["checkpoint_epochs"],
        checkpoint_dir=pool_cfg["ckpt_dir"],
        dataset_name=np_cfg["dataset"],
        channel=channel,
        num_classes=num_classes,
        im_size=im_size,
        device=device,
    )
    precompute_cfg = np_cfg["precompute"]
    cache_path = str(precompute_cfg["cache_path"]).format(
        dataset=np_cfg["dataset"],
        ipc=int(np_cfg["ipc"]),
        seed=int(np_cfg.get("seed", 0)),
    )
    lock_file = _locked_cache(cache_path)
    try:
        targets = precompute_targets(
            pool,
            dataset,
            num_classes,
            int(np_cfg["ipc"]),
            int(precompute_cfg["batch_size"]),
            int(precompute_cfg["kmeans_iterations"]),
            int(np_cfg.get("seed", 0)),
            cache_path,
            np_cfg["dataset"],
            cache_extra={"normalization": np_cfg.get("normalization", "default")},
            cluster_method=str(precompute_cfg.get("cluster_method", "kmeans")),
            hdbscan_min_cluster_size=int(precompute_cfg.get("hdbscan_min_cluster_size", 25)),
            hdbscan_min_samples=int(precompute_cfg.get("hdbscan_min_samples", 5)),
        )
    finally:
        import fcntl

        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        lock_file.close()
    return NPRegularizer(np_cfg, pool, targets, num_classes, device)
