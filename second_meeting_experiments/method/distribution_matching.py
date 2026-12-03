"""Distribution-matching baselines with random frozen encoders."""

import json
from typing import Callable

import torch
from torch import nn

from model.embedder_pool import EmbedderPool
from model.nets import get_net
from registry import register_method
from utils.diffaugment import DiffAugmentParams, diff_augment_official, sample_augment_token
from utils.capm_targets import precompute_targets, precompute_test_centroids
from utils.profiling import nvtx_range

from .base import BaseDistiller
from .common import (
    clamp_to_valid_range,
    init_syn_from_real,
    normalized_clamp_bounds,
    real_batch_per_class,
)
from .dm_core import feature_mean_matching_loss
from .gradient_matching import SiameseDiffAugment
from .idc import MultiFormation


def _multi_kernel_mmd(
    real: torch.Tensor,
    synthetic: torch.Tensor,
    scales: list[float],
) -> torch.Tensor:
    """Biased multi-kernel MMD with the official M3D RBF bandwidth heuristic."""
    joined = torch.cat((real.detach(), synthetic.detach()), dim=0)
    distances = torch.pdist(joined).square()
    # Official M3D (m3dloss.py) uses the mean of the off-diagonal pairwise
    # squared distances of the joint batch, which equals the mean over the
    # pdist entries.
    bandwidth = distances.mean().clamp_min(1e-6)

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

    def __init__(self, args, dst_train, dst_test, device, dist_ctx=None):
        super().__init__(args, dst_train, dst_test, device, dist_ctx=dist_ctx)
        info = self.cfg["dataset_info"]
        self.channel = int(info["channel"])
        self.num_classes = int(info["num_classes"])
        self.im_size = tuple(info["im_size"])
        self.image_min, self.image_max = normalized_clamp_bounds(
            info.get("mean"), info.get("std"), self.device
        )
        self.ipc = int(self.cfg["ipc"])
        self.dcfg = self.cfg["distill"]
        self.generator = torch.Generator().manual_seed(int(self.cfg.get("seed", 0)))
        self.use_dsa = bool(self.cfg.get("dsa", self.use_dsa))
        self.diffaug_impl = str(self.cfg.get("diffaug_impl", "local"))
        self.loss_reduction = str(self.cfg.get("loss_reduction", "mean"))
        if self.loss_reduction not in {"mean", "sum"}:
            raise ValueError("loss_reduction must be 'mean' or 'sum'")
        self.official_aug_params = DiffAugmentParams()
        # Condensation-time augmentation defaults to ``dsa_strategy`` (which
        # also drives evaluation); methods like official M3D use a lighter
        # strategy during distillation and set ``distill_dsa_strategy``.
        self.distill_dsa_strategy = str(self.cfg.get(
            "distill_dsa_strategy",
            self.cfg.get("dsa_strategy", "color_crop_cutout_flip_scale_rotate"),
        ))
        self.augment = SiameseDiffAugment(
            self.distill_dsa_strategy,
            int(self.cfg.get("dsa_pad", 4)),
            self.generator,
        )
        self._np_aug_syn: list[torch.Tensor] = []
        self.np_reg = self._maybe_build_np_regularizer()

    def _new_network(self) -> nn.Module:
        net = get_net(
            self.cfg["model"], self.channel, self.num_classes, self.im_size
        # The released DM loop calls ``net.train()`` after construction.  For
        # ConvNet3IN this has no stochastic state effect, but preserving the
        # mode is part of the official contract (and matters for BN/Dropout
        # variants).
        ).to(self.device).train()
        net.requires_grad_(False)
        return net

    def _augment_many(self, *image_batches: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if not self.use_dsa:
            return image_batches
        if self.diffaug_impl == "official":
            seed = int(torch.randint(0, 100000, (), generator=self.generator))
            strategy = self.distill_dsa_strategy
            # 同一 seed 各次调用的 token 必然相同，只采样一次，省 GPU→CPU 同步。
            token = sample_augment_token(
                strategy, seed, self.official_aug_params, image_batches[0].device
            )
            return tuple(
                diff_augment_official(
                    images,
                    strategy,
                    seed=seed,
                    params=self.official_aug_params,
                    token=token,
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
        # Match Algorithm 1 and the released DM code literally: each class gets
        # its own Siamese augmentation draw and its own real/synthetic forward.
        # Concatenating classes is mathematically equivalent for ConvNet3IN but
        # changes kernel batch shapes and therefore is not the strict baseline.
        total = images.new_zeros(())
        for class_idx in range(self.num_classes):
            real = real_by_class[class_idx].to(self.device)
            synthetic = images[labels == class_idx]
            class_loss, _ = self._classwise_loss_with_view(net, real, synthetic)
            total = total + class_loss
        return total / self.num_classes if self.loss_reduction == "mean" else total

    def _initialize_synthetic_images(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Build the class-major synthetic initialization for this method.

        Keeping initialization behind a hook lets controlled variants replace
        only the starting images (for example, RDED selection) while reusing
        the exact DM optimization loop, augmentation, clamping, and logging.
        The default path is intentionally identical to the historical DM
        implementation.
        """
        return init_syn_from_real(
            self.dst_train,
            self.num_classes,
            self.ipc,
            self.channel,
            self.im_size,
            generator=self.generator,
            init=str(self.cfg.get("init", "real")),
            factor=int(self.cfg.get("factor", 1)),
        )

    def _classwise_loss_with_view(
        self,
        net: nn.Module,
        real_images: torch.Tensor,
        synthetic_images: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute one class loss while preserving subclass feature losses.

        DM overrides ``feature_loss`` with the shared squared-mean-matching
        core; M3D and other registered random-feature methods intentionally
        provide different feature losses and must not be silently rewritten.
        """
        real_augmented, synthetic_augmented = self._augment_pair(
            real_images, synthetic_images
        )
        real_features = EmbedderPool.forward_embed(net, real_augmented).detach()
        synthetic_features = EmbedderPool.forward_embed(net, synthetic_augmented)
        return self.feature_loss(real_features, synthetic_features), synthetic_augmented

    def distill(self):
        images, labels = self._initialize_synthetic_images()
        images = nn.Parameter(images.to(self.device))
        labels = labels.to(self.device)
        image_optimizer = torch.optim.SGD(
            [images],
            lr=float(self.dcfg["image_lr"]),
            momentum=float(self.cfg.get("image_momentum", 0.5)),
        )
        # DDP：初始化完成后按 rank 分流真实数据采样（rank0 保持原随机流）。
        self._shard_generator(self.generator)
        history_losses: list[torch.Tensor] = []
        log_interval = int(self.dcfg["log_interval"])
        for iteration in range(1, int(self.dcfg["iterations"]) + 1):
            net = self._new_network()
            real_by_class = real_batch_per_class(
                self.dst_train,
                self.num_classes,
                int(self.dcfg["batch_real_per_class"]),
                generator=self.generator,
                device=self.device,
                replacement=False,
            )
            image_optimizer.zero_grad(set_to_none=True)
            self._np_aug_syn = []
            with nvtx_range(f"{self.method_name}.loss"), self._autocast():
                loss = self._distribution_loss(net, images, labels, real_by_class)
                # main_loss_value 仅 np_reg 开启时被 finish_step 消费，避免无谓同步。
                main_loss_value = float(loss.detach()) if self.np_reg is not None else None
                if self.np_reg is not None and self._np_aug_syn:
                    aug_syn = torch.cat(self._np_aug_syn)
                    loss = loss + self.np_reg.loss(aug_syn, labels.to(self.device))
            with nvtx_range(f"{self.method_name}.backward"):
                loss.backward()
            self._opt_step(image_optimizer)
            if self.image_min is not None and self.image_max is not None:
                with torch.no_grad():
                    images.copy_(
                        clamp_to_valid_range(images, self.image_min, self.image_max)
                    )
            if self.np_reg is not None:
                # finish_step expects the main-loss total summed over classes.
                if self.loss_reduction == "mean":
                    main_loss_value *= self.num_classes
                self.np_reg.finish_step(main_loss_value)

            # 延迟物化：每 iter 只保留 detach 的标量，收尾一次性 D2H，
            # 不再每 iter 为 history 做一次 GPU→CPU 同步。
            history_losses.append(loss.detach())
            if self._is_main and (iteration == 1 or iteration % log_interval == 0):
                print(f"[{self.method_name} {iteration}/{self.dcfg['iterations']}] "
                      f"loss={float(loss.detach()):.4f}")

        loss_values = torch.stack(history_losses).cpu().tolist()
        history = [
            {"iter": iteration, "loss": value}
            for iteration, value in enumerate(loss_values, start=1)
        ]

        if self._is_main:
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
        return feature_mean_matching_loss(real, synthetic)


@register_method("dm_global_mean", "distiller")
class DMGlobalMean(DM):
    """Ablation that matches one global real/synthetic feature mean.

    Real sampling, the fresh random ConvNet3IN, Siamese DiffAugment, optimizer,
    and pixel projection are unchanged from DM.  Only the class-wise sum is
    replaced by one loss over the class-balanced concatenated batches.  This
    deliberately permits errors from different classes to cancel and must not
    be reported as the official DM baseline.
    """

    def _distribution_loss(
        self,
        net: nn.Module,
        images: torch.Tensor,
        labels: torch.Tensor,
        real_by_class,
    ) -> torch.Tensor:
        del labels
        real = torch.cat(
            [real_by_class[class_idx].to(self.device) for class_idx in range(self.num_classes)],
            dim=0,
        )
        loss, _ = self._classwise_loss_with_view(net, real, images)
        return loss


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

    def __init__(self, args, dst_train, dst_test, device, dist_ctx=None):
        super().__init__(args, dst_train, dst_test, device, dist_ctx=dist_ctx)
        info = self.cfg["dataset_info"]
        pool_cfg = self.cfg["pool"]
        # Pool construction initializes networks and therefore consumes the
        # process-global RNG.  Restore both RNG domains after building the
        # frozen teacher/cache so lambda=0 uses the same random-network stream
        # as the plain DM runner.
        cpu_rng_state = torch.get_rng_state()
        cuda_rng_state = (
            torch.cuda.get_rng_state_all()
            if torch.device(self.device).type == "cuda"
            else None
        )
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
        torch.set_rng_state(cpu_rng_state)
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state_all(cuda_rng_state)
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
        self.image_min, self.image_max = normalized_clamp_bounds(
            info.get("mean"), info.get("std"), self.device
        )
        diagnostics_cfg = self.cfg.get("diagnostics", {})
        self.diagnostics_enabled = bool(diagnostics_cfg.get("enabled", False))
        self.diagnostics_interval = int(diagnostics_cfg.get("interval", 1000))
        if self.diagnostics_enabled and self.diagnostics_interval < 1:
            raise ValueError("diagnostics.interval must be positive")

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
        # DDP：初始化完成后按 rank 分流真实数据采样（rank0 保持原随机流）；
        # pool_generator 不分流，各 rank 采样同一组视角，保持 loss 结构一致。
        self._shard_generator(self.generator)
        history = []
        diagnostic_records = []
        for iteration in range(1, int(self.dcfg["iterations"]) + 1):
            net = self._new_network()
            real_by_class = real_batch_per_class(
                self.dst_train,
                self.num_classes,
                int(self.dcfg["batch_real_per_class"]),
                generator=self.generator,
                device=self.device,
                replacement=False,
            )
            sampled_views = self.pool.sample_views(
                self.num_classes,
                self.pool_generator,
                weights=self.pool_view_weights,
            )
            image_optimizer.zero_grad(set_to_none=True)
            train_total = self._pool_images.new_zeros(())
            centroid_total = self._pool_images.new_zeros(())
            class_centroid_losses = []
            real_augs = []
            synthetic_augs = []
            class_slices = []
            real_offset = 0
            synthetic_offset = 0
            with nvtx_range(f"{self.method_name}.loss"), self._autocast():
                for class_idx, view in enumerate(sampled_views):
                    real_images = real_by_class[class_idx]
                    synthetic = self._pool_images[class_idx * self.ipc:(class_idx + 1) * self.ipc]
                    real_images, synthetic = self._augment_pair(real_images, synthetic)
                    real_augs.append(real_images)
                    synthetic_augs.append(synthetic)
                    class_slices.append(
                        (
                            real_offset,
                            real_offset + real_images.shape[0],
                            synthetic_offset,
                            synthetic_offset + synthetic.shape[0],
                        )
                    )
                    real_offset += real_images.shape[0]
                    synthetic_offset += synthetic.shape[0]
                # Keep the DM branch bit-for-bit aligned with RandomFeatureDistiller:
                # concatenate all classes and perform one real/synthetic forward.
                train_features = EmbedderPool.forward_embed(
                    net, torch.cat(real_augs)
                ).detach()
                synthetic_features = EmbedderPool.forward_embed(
                    net, torch.cat(synthetic_augs)
                )
                for real_start, real_end, synthetic_start, synthetic_end in class_slices:
                    train_total = train_total + self._dm_loss(
                        train_features[real_start:real_end],
                        synthetic_features[synthetic_start:synthetic_end],
                    )
                for class_idx, view in enumerate(sampled_views):
                    synthetic = synthetic_augs[class_idx]
                    class_centroid_loss = self._pool_centroid_loss(
                        view, class_idx, synthetic
                    )
                    centroid_total = centroid_total + class_centroid_loss
                    class_centroid_losses.append(class_centroid_loss)
                normalizer = self.num_classes if self.loss_reduction == "mean" else 1.0
                loss = (train_total + self.oracle_lambda * centroid_total) / normalizer
            # 单次同步取齐三个标量；isfinite 守护改为各 rank 一致的全局判断，
            # 避免部分 rank 跳过 all-reduce 导致集合通信挂死。
            loss_value, train_value, centroid_value = torch.stack(
                [
                    loss.detach(),
                    train_total.detach() / normalizer,
                    centroid_total.detach() / normalizer,
                ]
            ).cpu().tolist()
            if not self._shared_isfinite(loss_value):
                if self._is_main:
                    print(
                        f"[{self.method_name} {iteration}/{self.dcfg['iterations']}] "
                        f"non-finite loss={loss_value}; skipping update"
                    )
                history.append({
                    "iter": iteration,
                    "loss": loss_value,
                    "l_train": train_value,
                    "l_pool_centroid": centroid_value,
                    "views": [self.pool.view_name(view) for view in sampled_views],
                    "skipped_nonfinite": True,
                })
                continue
            if self.diagnostics_enabled and (
                iteration == 1 or iteration % self.diagnostics_interval == 0
            ):
                # Measure both component gradients on the same graph before the
                # actual optimizer backward.  The update below still uses only
                # ``loss`` and is therefore unchanged by diagnostics.
                dm_component = train_total / normalizer
                oracle_component = centroid_total / normalizer
                dm_gradient = torch.autograd.grad(
                    dm_component,
                    self._pool_images,
                    retain_graph=True,
                )[0]
                oracle_gradient = torch.autograd.grad(
                    oracle_component,
                    self._pool_images,
                    retain_graph=True,
                )[0]
                dm_norm = torch.linalg.vector_norm(dm_gradient)
                oracle_norm = torch.linalg.vector_norm(oracle_gradient)
                denominator = dm_norm * oracle_norm
                if float(denominator.detach()) > 0.0:
                    cosine = (dm_gradient * oracle_gradient).sum() / denominator
                else:
                    cosine = dm_norm.new_zeros(())
                diagnostic_records.append(
                    {
                        "iter": iteration,
                        "dm_grad_norm": float(dm_norm.detach().cpu()),
                        "oracle_grad_norm": float(oracle_norm.detach().cpu()),
                        "weighted_oracle_grad_norm": float(
                            (abs(self.oracle_lambda) * oracle_norm).detach().cpu()
                        ),
                        "grad_cosine": float(cosine.detach().cpu()),
                        "centroid_class_errors": [
                            float(value.detach().cpu())
                            for value in class_centroid_losses
                        ],
                    }
                )
            with nvtx_range(f"{self.method_name}.backward"):
                loss.backward()
            self._opt_step(image_optimizer)
            if self.image_min is not None and self.image_max is not None:
                with torch.no_grad():
                    self._pool_images.copy_(
                        clamp_to_valid_range(
                            self._pool_images, self.image_min, self.image_max
                        )
                    )

            record = {
                "iter": iteration,
                "loss": loss_value,
                "l_train": train_value,
                "l_pool_centroid": centroid_value,
                "views": [self.pool.view_name(view) for view in sampled_views],
            }
            history.append(record)
            if self._is_main and (iteration == 1 or iteration % int(self.dcfg["log_interval"]) == 0):
                print(
                    f"[{self.method_name} {iteration}/{self.dcfg['iterations']}] "
                    f"loss={record['loss']:.4f} "
                    f"l_train={record['l_train']:.4f} "
                    f"l_pool_centroid={record['l_pool_centroid']:.4f}"
                )

        if self._is_main:
            with open(self.out_dir / "history.json", "w", encoding="utf-8") as file:
                json.dump(history, file, ensure_ascii=False, indent=1)
            if self.diagnostics_enabled:
                with open(self.out_dir / "diagnostics.json", "w", encoding="utf-8") as file:
                    json.dump(
                        {
                            "oracle_lambda": self.oracle_lambda,
                            "loss_reduction": self.pool_loss_reduction,
                            "records": diagnostic_records,
                        },
                        file,
                        ensure_ascii=False,
                        indent=1,
                    )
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
                "diagnostics_enabled": self.diagnostics_enabled,
            },
        }


@register_method("m3d", "distiller")
class M3D(RandomFeatureDistiller):
    """Dataset Condensation by Minimizing Maximum Mean Discrepancy.

    Mirrors the official implementation (Hansong-Zhang/M3D): one frozen random
    encoder serves ``ipm`` consecutive iterations, each class takes its own
    optimizer step, and stored synthetic images are expanded by the IDC-style
    factor decoder (factor x factor crops upsampled to full size) both during
    matching and in the returned artifact.
    """

    def __init__(self, args, dst_train, dst_test, device, dist_ctx=None):
        super().__init__(args, dst_train, dst_test, device, dist_ctx=dist_ctx)
        self.factor = int(self.cfg.get("factor", 2))
        if self.factor < 1:
            raise ValueError("M3D factor 必须不小于 1")
        self.ipm = int(self.cfg.get("ipm", 5))
        if self.ipm < 1:
            raise ValueError("M3D ipm 必须为正数")
        # Images live in normalized pixel space, so the dataset mean (0.0) is a
        # neutral pad value; CIFAR-10 (32x32) with factor 2 needs no padding.
        self.decoder = MultiFormation(
            self.factor,
            "single",
            self.im_size,
            0.0,
            self.generator,
        )
        # Official M3D applies DiffAug(color+crop+cutout) to every batch at
        # condensation time, i.e. the multi-op ("M") augmentation mode.
        self.official_aug_params = DiffAugmentParams(aug_mode="M")
        info = self.cfg["dataset_info"]
        self.image_min, self.image_max = normalized_clamp_bounds(
            info.get("mean"), info.get("std"), self.device
        )

    def feature_loss(self, real: torch.Tensor, synthetic: torch.Tensor) -> torch.Tensor:
        return _multi_kernel_mmd(
            real,
            synthetic,
            [float(scale) for scale in self.cfg.get("kernel_scales", [0.5, 1.0, 2.0])],
        )

    def _decoded_class(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        class_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        selected = images[labels == class_idx]
        selected_labels = labels[labels == class_idx]
        return self.decoder.decode(selected, selected_labels, bound=-1)

    def distill(self):
        images, labels = init_syn_from_real(
            self.dst_train,
            self.num_classes,
            self.ipc,
            self.channel,
            self.im_size,
            generator=self.generator,
            init=str(self.cfg.get("init", "real")),
            factor=self.factor,
        )
        images = nn.Parameter(images.to(self.device))
        labels = labels.to(self.device)
        image_optimizer = torch.optim.SGD(
            [images],
            lr=float(self.dcfg["image_lr"]),
            momentum=float(self.cfg.get("image_momentum", 0.5)),
        )
        # DDP：初始化完成后按 rank 分流真实数据采样（rank0 保持原随机流）。
        self._shard_generator(self.generator)
        net = None
        history_losses: list[torch.Tensor] = []
        log_interval = int(self.dcfg["log_interval"])
        for iteration in range(1, int(self.dcfg["iterations"]) + 1):
            if net is None or (iteration - 1) % self.ipm == 0:
                net = self._new_network()
            real_by_class = real_batch_per_class(
                self.dst_train,
                self.num_classes,
                int(self.dcfg["batch_real_per_class"]),
                generator=self.generator,
                device=self.device,
            )
            # device 侧 float64 累加（fp32→fp64 精确、顺序不变），逐 class 的
            # float() 同步降为每 iter 零次（仅打印点同步一次）。
            loss_acc = torch.zeros((), dtype=torch.float64, device=self.device)
            for class_idx in range(self.num_classes):
                image_optimizer.zero_grad(set_to_none=True)
                with nvtx_range(f"{self.method_name}.loss"), self._autocast():
                    real = real_by_class[class_idx].to(self.device)
                    synthetic, _ = self._decoded_class(images, labels, class_idx)
                    real, synthetic = self._augment_pair(real, synthetic)
                    real_features = EmbedderPool.forward_embed(net, real).detach()
                    synthetic_features = EmbedderPool.forward_embed(net, synthetic)
                    loss = self.feature_loss(real_features, synthetic_features)
                with nvtx_range(f"{self.method_name}.backward"):
                    loss.backward()
                self._opt_step(image_optimizer)
                loss_acc += loss.detach()
            if self.image_min is not None and self.image_max is not None:
                with torch.no_grad():
                    images.copy_(
                        clamp_to_valid_range(images, self.image_min, self.image_max)
                    )

            history_losses.append(loss_acc)
            if self._is_main and (iteration == 1 or iteration % log_interval == 0):
                print(f"[{self.method_name} {iteration}/{self.dcfg['iterations']}] "
                      f"loss={float(loss_acc) / self.num_classes:.4f}")

        # Official evaluation trains on the decoded (factor-expanded) set.
        decoded_images = []
        decoded_labels = []
        with torch.no_grad():
            for class_idx in range(self.num_classes):
                output, output_labels = self._decoded_class(images, labels, class_idx)
                decoded_images.append(output)
                decoded_labels.append(output_labels)
        output_images = torch.cat(decoded_images)
        output_labels = torch.cat(decoded_labels)

        loss_values = torch.stack(history_losses).cpu().tolist()
        history = [
            {"iter": iteration, "loss": value / self.num_classes}
            for iteration, value in enumerate(loss_values, start=1)
        ]
        if self._is_main:
            with open(self.out_dir / "history.json", "w", encoding="utf-8") as file:
                json.dump(history, file, ensure_ascii=False, indent=1)
        return {
            "images": output_images.detach().cpu(),
            "labels": output_labels.detach().cpu(),
            "info": {
                "final_loss": history[-1]["loss"],
                "iterations": int(self.dcfg["iterations"]),
                "stored_ipc": self.ipc,
                "expanded_samples": int(output_images.shape[0]),
            },
        }
