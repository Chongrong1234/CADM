"""Distribution-matching baselines with random frozen encoders."""

import json
from typing import Callable

import torch
from torch import nn

from model.embedder_pool import EmbedderPool
from model.nets import get_net
from registry import register_method
from utils.diffaugment import DiffAugmentParams, diff_augment_official
from utils.capm_targets import precompute_targets, precompute_test_centroids

from .base import BaseDistiller
from .common import init_syn_from_real, real_batch_per_class
from .gradient_matching import SiameseDiffAugment


def _multi_kernel_mmd(
    real: torch.Tensor,
    synthetic: torch.Tensor,
    scales: list[float],
) -> torch.Tensor:
    """Biased multi-kernel MMD with data-dependent RBF bandwidth."""
    joined = torch.cat((real.detach(), synthetic.detach()), dim=0)
    distances = torch.pdist(joined).square()
    bandwidth = distances.median().clamp_min(1e-6)

    def kernel(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        squared = torch.cdist(left, right).square()
        return sum(torch.exp(-squared / (bandwidth * scale)) for scale in scales)

    return (
        kernel(real, real).mean()
        + kernel(synthetic, synthetic).mean()
        - 2 * kernel(real, synthetic).mean()
    )


class RandomFeatureDistiller(BaseDistiller):
    """Match distributions under a newly sampled frozen encoder each step."""

    feature_loss: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    use_dsa = False

    def __init__(self, args, dst_train, dst_test, device):
        super().__init__(args, dst_train, dst_test, device)
        info = self.cfg["dataset_info"]
        self.channel = int(info["channel"])
        self.num_classes = int(info["num_classes"])
        self.im_size = tuple(info["im_size"])
        self.ipc = int(self.cfg["ipc"])
        self.dcfg = self.cfg["distill"]
        self.generator = torch.Generator().manual_seed(int(self.cfg.get("seed", 0)))
        self.use_dsa = bool(self.cfg.get("dsa", self.use_dsa))
        self.diffaug_impl = str(self.cfg.get("diffaug_impl", "local"))
        self.loss_reduction = str(self.cfg.get("loss_reduction", "mean"))
        if self.loss_reduction not in {"mean", "sum"}:
            raise ValueError("loss_reduction must be 'mean' or 'sum'")
        self.official_aug_params = DiffAugmentParams()
        self.augment = SiameseDiffAugment(
            str(self.cfg.get("dsa_strategy", "color_crop_cutout_flip_scale_rotate")),
            int(self.cfg.get("dsa_pad", 4)),
            self.generator,
        )
        self._np_aug_syn: list[torch.Tensor] = []
        self.np_reg = self._maybe_build_np_regularizer()

    def _new_network(self) -> nn.Module:
        net = get_net(
            self.cfg["model"], self.channel, self.num_classes, self.im_size
        ).to(self.device).eval()
        net.requires_grad_(False)
        return net

    def _augment_many(self, *image_batches: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if not self.use_dsa:
            return image_batches
        if self.diffaug_impl == "official":
            seed = int(torch.randint(0, 100000, (), generator=self.generator))
            strategy = str(self.cfg.get("dsa_strategy", "color_crop_cutout_flip_scale_rotate"))
            return tuple(
                diff_augment_official(
                    images,
                    strategy,
                    seed=seed,
                    params=self.official_aug_params,
                )
                for images in image_batches
            )
        if self.diffaug_impl != "local":
            raise ValueError(f"Unknown diffaug_impl: {self.diffaug_impl}")
        params = self.augment.sample(*image_batches[0].shape[-2:])
        return tuple(self.augment.apply(images, params) for images in image_batches)

    def _augment_pair(
        self,
        real_images: torch.Tensor,
        synthetic_images: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        real_aug, syn_aug = self._augment_many(real_images, synthetic_images)
        if self.np_reg is not None:
            # Keep the exact augmented synthetic view so the NP branch matches
            # the main loss on the same transformed batch (repo convention).
            self._np_aug_syn.append(syn_aug)
        return real_aug, syn_aug

    def _maybe_build_np_regularizer(self):
        np_cfg = self.cfg.get("np")
        if not np_cfg or not np_cfg.get("enabled", True):
            return None
        from .np_regularizer import build_np_regularizer

        return build_np_regularizer(
            np_cfg,
            self.dst_train,
            self.channel,
            self.num_classes,
            self.im_size,
            str(self.device),
        )

    def _distribution_loss(
        self,
        net: nn.Module,
        images: torch.Tensor,
        labels: torch.Tensor,
        real_by_class,
    ) -> torch.Tensor:
        total = images.new_zeros(())
        for class_idx in range(self.num_classes):
            real = real_by_class[class_idx].to(self.device)
            synthetic = images[labels == class_idx]
            real, synthetic = self._augment_pair(real, synthetic)
            real_features = EmbedderPool.forward_embed(net, real).detach()
            synthetic_features = EmbedderPool.forward_embed(net, synthetic)
            total = total + self.feature_loss(real_features, synthetic_features)
        return total / self.num_classes if self.loss_reduction == "mean" else total

    def distill(self):
        images, labels = init_syn_from_real(
            self.dst_train,
            self.num_classes,
            self.ipc,
            self.channel,
            self.im_size,
            generator=self.generator,
            init=str(self.cfg.get("init", "real")),
            factor=int(self.cfg.get("factor", 1)),
        )
        images = nn.Parameter(images.to(self.device))
        labels = labels.to(self.device)
        image_optimizer = torch.optim.SGD(
            [images],
            lr=float(self.dcfg["image_lr"]),
            momentum=float(self.cfg.get("image_momentum", 0.5)),
        )
        history = []
        for iteration in range(1, int(self.dcfg["iterations"]) + 1):
            net = self._new_network()
            real_by_class = real_batch_per_class(
                self.dst_train,
                self.num_classes,
                int(self.dcfg["batch_real_per_class"]),
                generator=self.generator,
                device=self.device,
            )
            image_optimizer.zero_grad(set_to_none=True)
            self._np_aug_syn = []
            loss = self._distribution_loss(net, images, labels, real_by_class)
            main_loss_value = float(loss.detach())
            if self.np_reg is not None and self._np_aug_syn:
                aug_syn = torch.cat(self._np_aug_syn)
                loss = loss + self.np_reg.loss(aug_syn, labels.to(self.device))
            loss.backward()
            image_optimizer.step()
            if self.np_reg is not None:
                self.np_reg.finish_step(main_loss_value)

            record = {"iter": iteration, "loss": float(loss.detach())}
            history.append(record)
            if iteration == 1 or iteration % int(self.dcfg["log_interval"]) == 0:
                print(f"[{self.method_name} {iteration}/{self.dcfg['iterations']}] "
                      f"loss={record['loss']:.4f}")

        with open(self.out_dir / "history.json", "w", encoding="utf-8") as file:
            json.dump(history, file, ensure_ascii=False, indent=1)
        return {
            "images": images.detach().cpu(),
            "labels": labels.detach().cpu(),
            "info": {
                "final_loss": history[-1]["loss"],
                "iterations": int(self.dcfg["iterations"]),
            },
        }


@register_method("dm", "distiller")
class DM(RandomFeatureDistiller):
    """Dataset Condensation with Distribution Matching."""

    @staticmethod
    def feature_loss(real: torch.Tensor, synthetic: torch.Tensor) -> torch.Tensor:
        return (real.mean(dim=0) - synthetic.mean(dim=0)).pow(2).sum()


@register_method("dm_pool_oracle_centroid", "distiller")
class DMPoolOracleCentroid(RandomFeatureDistiller):
    """DM plus test centroids from the frozen embedding pool.

    The first term remains standard random-network DM.  The auxiliary term
    samples one architecture/checkpoint view per class and matches synthetic
    features to that view's cached test-set class centroid.  No random network
    is used to define the test target.  As with every prototype/centroid term
    in this repository, the auxiliary branch sees the same augmented synthetic
    view as the DM branch and operates in the view's normalized feature space.
    """

    def __init__(self, args, dst_train, dst_test, device):
        super().__init__(args, dst_train, dst_test, device)
        info = self.cfg["dataset_info"]
        pool_cfg = self.cfg["pool"]
        self.pool = EmbedderPool(
            archs=pool_cfg["archs"],
            checkpoint_epochs=pool_cfg["checkpoint_epochs"],
            checkpoint_dir=pool_cfg["ckpt_dir"],
            dataset_name=self.cfg["dataset"],
            channel=int(info["channel"]),
            num_classes=int(info["num_classes"]),
            im_size=tuple(info["im_size"]),
            device=str(device),
        )
        self.pool_generator = torch.Generator().manual_seed(
            int(self.cfg.get("seed", 0)) + 100003
        )
        weighting = pool_cfg.get("epoch_weighting", {})
        if str(weighting.get("mode", "uniform")) == "power":
            self.pool_view_weights = self.pool.epoch_view_weights(
                alpha=float(weighting.get("alpha", 0.0)),
                floor=float(weighting.get("floor", 0.0)),
            )
        else:
            self.pool_view_weights = None

        precompute_cfg = self.cfg["precompute"]
        target_cache = str(precompute_cfg["train_target_cache"]).format(
            dataset=self.cfg["dataset"],
            ipc=int(self.cfg["ipc"]),
            seed=int(self.cfg.get("seed", 0)),
        )
        self.targets = precompute_targets(
            pool=self.pool,
            dataset=self.dst_train,
            num_classes=int(info["num_classes"]),
            ipc=int(self.cfg["ipc"]),
            batch_size=int(precompute_cfg["batch_size"]),
            kmeans_iterations=int(precompute_cfg["kmeans_iterations"]),
            seed=int(self.cfg.get("seed", 0)),
            cache_path=target_cache,
            dataset_name=self.cfg["dataset"],
            cache_extra={"normalization": self.cfg.get("normalization", "default")},
        )
        centroid_cache = str(precompute_cfg["test_centroid_cache"]).format(
            dataset=self.cfg["dataset"],
            ipc=int(self.cfg["ipc"]),
            seed=int(self.cfg.get("seed", 0)),
        )
        self.test_centroids = precompute_test_centroids(
            pool=self.pool,
            dataset=self.dst_test,
            targets=self.targets,
            num_classes=int(info["num_classes"]),
            batch_size=int(precompute_cfg["batch_size"]),
            cache_path=centroid_cache,
            dataset_name=self.cfg["dataset"],
        )
        oracle_cfg = self.cfg["oracle_centroid"]
        if str(oracle_cfg["source"]) != "test":
            raise ValueError("dm_pool_oracle_centroid currently supports source='test' only")
        self.oracle_lambda = float(oracle_cfg["lambda"])
        if self.oracle_lambda < 0:
            raise ValueError("oracle_centroid.lambda must be non-negative")
        self.pool_loss_reduction = str(oracle_cfg.get("loss_reduction", "mean"))
        if self.pool_loss_reduction not in {"mean", "sum"}:
            raise ValueError("oracle_centroid.loss_reduction must be 'mean' or 'sum'")
        self.pool_targets = {}
        for view in self.pool.views:
            train_target = self.targets["views"][view]
            self.pool_targets[view] = {
                "feature_mean": train_target["feature_mean"].to(self.device),
                "feature_std": train_target["feature_std"].to(self.device),
                "test_class_means": self.test_centroids["views"][view][
                    "class_means"
                ].to(self.device),
            }
        # Clamp synthetic images to the valid normalized range after every
        # step, mirroring CAPMDistiller; without it a spiked gradient can push
        # pixels to inf and poison the run with NaN (observed on seed 44).
        self.image_min = None
        self.image_max = None
        if "mean" in info and "std" in info:
            mean = torch.as_tensor(info["mean"], dtype=torch.float32, device=self.device)
            std = torch.as_tensor(info["std"], dtype=torch.float32, device=self.device)
            self.image_min = ((0.0 - mean) / std).view(1, -1, 1, 1)
            self.image_max = ((1.0 - mean) / std).view(1, -1, 1, 1)

    @staticmethod
    def _dm_loss(real_features: torch.Tensor, synthetic_features: torch.Tensor) -> torch.Tensor:
        return (real_features.mean(dim=0) - synthetic_features.mean(dim=0)).square().sum()

    def _pool_centroid_loss(
        self,
        view,
        class_idx: int,
        synthetic: torch.Tensor,
    ) -> torch.Tensor:
        # ``synthetic`` must be the same augmented batch the DM branch saw, so
        # the centroid term always operates on augmented data in the view's
        # normalized feature space.
        target = self.pool_targets[view]
        features = self.pool.forward_embed(self.pool.get(view), synthetic)
        features = (features - target["feature_mean"]) / target["feature_std"]
        difference = features.mean(dim=0) - target["test_class_means"][class_idx]
        if self.pool_loss_reduction == "sum":
            return difference.square().sum()
        return difference.square().mean()

    def distill(self):
        images, labels = init_syn_from_real(
            self.dst_train,
            self.num_classes,
            self.ipc,
            self.channel,
            self.im_size,
            generator=self.generator,
            init=str(self.cfg.get("init", "real")),
            factor=int(self.cfg.get("factor", 1)),
        )
        self._pool_images = nn.Parameter(images.to(self.device))
        labels = labels.to(self.device)
        image_optimizer = torch.optim.SGD(
            [self._pool_images],
            lr=float(self.dcfg["image_lr"]),
            momentum=float(self.cfg.get("image_momentum", 0.5)),
        )
        history = []
        for iteration in range(1, int(self.dcfg["iterations"]) + 1):
            net = self._new_network()
            real_by_class = real_batch_per_class(
                self.dst_train,
                self.num_classes,
                int(self.dcfg["batch_real_per_class"]),
                generator=self.generator,
                device=self.device,
            )
            sampled_views = self.pool.sample_views(
                self.num_classes,
                self.pool_generator,
                weights=self.pool_view_weights,
            )
            image_optimizer.zero_grad(set_to_none=True)
            train_total = self._pool_images.new_zeros(())
            centroid_total = self._pool_images.new_zeros(())
            for class_idx, view in enumerate(sampled_views):
                real_images = real_by_class[class_idx]
                synthetic = self._pool_images[class_idx * self.ipc:(class_idx + 1) * self.ipc]
                real_images, synthetic = self._augment_pair(real_images, synthetic)
                train_features = EmbedderPool.forward_embed(net, real_images).detach()
                synthetic_features = EmbedderPool.forward_embed(net, synthetic)
                train_total = train_total + self._dm_loss(train_features, synthetic_features)
                centroid_total = centroid_total + self._pool_centroid_loss(
                    view, class_idx, synthetic
                )
            normalizer = self.num_classes if self.loss_reduction == "mean" else 1.0
            loss = (train_total + self.oracle_lambda * centroid_total) / normalizer
            if not torch.isfinite(loss.detach()):
                print(
                    f"[{self.method_name} {iteration}/{self.dcfg['iterations']}] "
                    f"non-finite loss={float(loss.detach())}; skipping update"
                )
                history.append({
                    "iter": iteration,
                    "loss": float(loss.detach()),
                    "l_train": float((train_total / normalizer).detach()),
                    "l_pool_centroid": float((centroid_total / normalizer).detach()),
                    "views": [self.pool.view_name(view) for view in sampled_views],
                    "skipped_nonfinite": True,
                })
                continue
            loss.backward()
            image_optimizer.step()
            if self.image_min is not None and self.image_max is not None:
                with torch.no_grad():
                    self._pool_images.copy_(
                        torch.maximum(
                            torch.minimum(self._pool_images, self.image_max),
                            self.image_min,
                        )
                    )

            record = {
                "iter": iteration,
                "loss": float(loss.detach()),
                "l_train": float((train_total / normalizer).detach()),
                "l_pool_centroid": float((centroid_total / normalizer).detach()),
                "views": [self.pool.view_name(view) for view in sampled_views],
            }
            history.append(record)
            if iteration == 1 or iteration % int(self.dcfg["log_interval"]) == 0:
                print(
                    f"[{self.method_name} {iteration}/{self.dcfg['iterations']}] "
                    f"loss={record['loss']:.4f} "
                    f"l_train={record['l_train']:.4f} "
                    f"l_pool_centroid={record['l_pool_centroid']:.4f}"
                )

        with open(self.out_dir / "history.json", "w", encoding="utf-8") as file:
            json.dump(history, file, ensure_ascii=False, indent=1)
        return {
            "images": self._pool_images.detach().cpu(),
            "labels": labels.detach().cpu(),
            "info": {
                "final_loss": history[-1]["loss"],
                "final_train_loss": history[-1]["l_train"],
                "final_pool_centroid_loss": history[-1]["l_pool_centroid"],
                "iterations": int(self.dcfg["iterations"]),
                "oracle_source": "embedding_pool_test_centroids",
                "oracle_lambda": self.oracle_lambda,
                "pool_archs": list(self.pool.arch_names),
                "pool_checkpoint_epochs": list(self.pool.checkpoint_epochs),
            },
        }


@register_method("m3d", "distiller")
class M3D(RandomFeatureDistiller):
    """Dataset Condensation by Minimizing MMD."""

    def feature_loss(self, real: torch.Tensor, synthetic: torch.Tensor) -> torch.Tensor:
        return _multi_kernel_mmd(
            real,
            synthetic,
            [float(scale) for scale in self.cfg.get("kernel_scales", [0.5, 1.0, 2.0])],
        )
