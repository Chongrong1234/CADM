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

from loss.capm import (
    ema_tanh_balanced_loss,
    greedy_prototype_loss,
    nearest_prototype_loss,
    random_prototype_loss,
    soft_weighted_prototype_loss,
)
from model.embedder_pool import EmbedderPool, ViewKey
from utils.capm_targets import _locked_cache, precompute_targets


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
        self.dm_ema = 0.0
        self.np_ema = 0.0
        self.np_ema_steps = 0
        self._last_raw_total = 0.0

    def _target(self, view: ViewKey, class_idx: int) -> Dict[str, torch.Tensor]:
        target = self.targets["views"][view]
        prototypes = target["prototypes"][class_idx].to(self.device)
        prototype_weights = target.get("prototype_weights")
        if prototype_weights is None:
            prototype_weights = torch.ones(
                prototypes.shape[0], dtype=prototypes.dtype, device=self.device
            )
        else:
            prototype_weights = prototype_weights[class_idx].to(self.device)
        return {
            "feature_mean": target["feature_mean"].to(self.device),
            "feature_std": target["feature_std"].to(self.device),
            "prototypes": prototypes,
            "prototype_weights": prototype_weights,
        }

    def _balance(self, raw_loss: torch.Tensor) -> torch.Tensor:
        if not self.balance_enabled or self.np_ema_steps == 0:
            return raw_loss
        return ema_tanh_balanced_loss(
            raw_loss,
            dm_ema=self.dm_ema,
            np_ema=self.np_ema,
            cap_multiplier=self.cap_multiplier,
            eps=self.balance_eps,
        )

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
        raw_total = 0.0
        for class_idx, view in enumerate(views):
            class_images = images[labels == class_idx]
            if class_images.shape[0] == 0:
                continue
            target = self._target(view, class_idx)
            features = self.pool.forward_embed(self.pool.get(view), class_images)
            features = (features - target["feature_mean"]) / target["feature_std"]
            if self.matching == "greedy":
                raw = greedy_prototype_loss(features, target["prototypes"])
            elif self.matching == "nearest":
                raw = nearest_prototype_loss(features, target["prototypes"])
            elif self.matching == "random":
                raw = random_prototype_loss(
                    features,
                    target["prototypes"],
                    generator=self.assignment_generator,
                )
            else:
                raw = soft_weighted_prototype_loss(
                    features,
                    target["prototypes"],
                    target["prototype_weights"],
                    entropic_regularization=self.ot_epsilon,
                    iterations=self.ot_iterations,
                )
            total = total + self.lambda_np * self._balance(raw)
            raw_total += float(raw.detach())
        self._last_raw_total = raw_total
        return total

    def finish_step(self, main_loss_total: float) -> None:
        """Update the balancing EMAs; call once per optimizer step.

        ``main_loss_total`` must be the main loss summed over classes (CAPM's
        dm_total convention); callers with mean-reduced main losses must
        multiply back by num_classes.
        """
        if not self.balance_enabled:
            return
        dm_mean = float(main_loss_total) / self.num_classes
        np_mean = self._last_raw_total / self.num_classes
        if self.np_ema_steps == 0:
            self.dm_ema = dm_mean
            self.np_ema = np_mean
        else:
            decay = self.ema_decay
            self.dm_ema = decay * self.dm_ema + (1.0 - decay) * dm_mean
            self.np_ema = decay * self.np_ema + (1.0 - decay) * np_mean
        self.np_ema_steps += 1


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
