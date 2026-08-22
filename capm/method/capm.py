"""DM-first centroid/prototype-regularized dataset distillation."""

import json
import os
import time
from typing import Dict, List, Tuple

import torch
import torch.distributed as dist
from torch import nn

from loss.capm import EmaTanhBalancer, prototype_matching_loss
from model.embedder_pool import EmbedderPool, ViewKey
from model.nets import get_net
from utils.diffaugment import DiffAugmentParams, diff_augment_official
from utils.profiling import nvtx_range
from utils.tensorboard_logging import add_history_record, create_summary_writer

from .common import (
    clamp_to_valid_range,
    init_syn_from_real,
    normalized_clamp_bounds,
    real_batch_per_class,
)
from .gradient_matching import SiameseDiffAugment


def build_embedder_pool(
    cfg: dict,
    channel: int,
    num_classes: int,
    im_size: Tuple[int, int],
    device: str,
) -> EmbedderPool:
    pool_cfg = cfg["pool"]
    return EmbedderPool(
        archs=pool_cfg["archs"],
        checkpoint_epochs=pool_cfg["checkpoint_epochs"],
        checkpoint_dir=pool_cfg["ckpt_dir"],
        dataset_name=cfg["dataset"],
        channel=channel,
        num_classes=num_classes,
        im_size=im_size,
        device=device,
    )


class CAPMDistiller:
    """Optimize synthetic images with DM plus a teacher-pool centroid term."""

    def __init__(
        self,
        cfg: dict,
        pool: EmbedderPool,
        targets: Dict,
        dataset,
        channel: int,
        num_classes: int,
        im_size: Tuple[int, int],
        device: str,
        amp: bool = False,
        distributed: bool | None = None,
        rank: int = 0,
        world_size: int = 1,
        initialization_medoid_indices: torch.Tensor | None = None,
        image_mean=None,
        image_std=None,
    ):
        self.cfg = cfg
        self.pool = pool
        self.targets = targets
        self.dataset = dataset
        self.channel = int(channel)
        self.num_classes = num_classes
        self.im_size = tuple(im_size)
        self.ipc = int(cfg["ipc"])
        self.device = torch.device(device)
        self.lambda_np = float(cfg["lambda_np"])
        self.dm_model = str(
            cfg.get("model", cfg.get("initialization", {}).get("target_arch", "ConvNet3IN"))
        )
        self.init_strategy = str(
            cfg.get("init", "medoid" if "initialization" in cfg else "real")
        )
        self.image_momentum = float(cfg.get("image_momentum", 0.5))
        self.optimizer_name = str(cfg.get("optimizer", "sgd")).lower()
        self.use_dsa = bool(cfg.get("dsa", False))
        # The prototype branch always sees the same augmented synthetic view as
        # the DM branch: every NP-type term in this repository is computed on
        # augmented data in the view's normalized feature space.
        self.np_use_dsa = self.use_dsa
        self.diffaug_impl = str(cfg.get("diffaug_impl", "local"))
        self.loss_reduction = str(cfg.get("loss_reduction", "sum"))
        if self.loss_reduction not in {"mean", "sum"}:
            raise ValueError("loss_reduction must be 'mean' or 'sum'")
        self.dsa_strategy = str(
            cfg.get("dsa_strategy", "color_crop_cutout_flip_scale_rotate")
        )
        self.dsa_pad = int(cfg.get("dsa_pad", 4))
        self.official_aug_params = DiffAugmentParams()
        self.prototype_matching = str(cfg.get("prototype_matching", "greedy"))
        if self.prototype_matching not in {"greedy", "nearest", "soft_ot", "random"}:
            raise ValueError(
                "prototype_matching must be 'greedy', 'nearest', 'soft_ot', or 'random'"
            )
        self.prototype_ot_epsilon = float(cfg.get("prototype_ot_epsilon", 0.5))
        self.prototype_ot_iterations = int(cfg.get("prototype_ot_iterations", 50))
        if self.prototype_matching == "soft_ot":
            if self.prototype_ot_epsilon <= 0.0:
                raise ValueError("prototype_ot_epsilon must be positive")
            if self.prototype_ot_iterations <= 0:
                raise ValueError("prototype_ot_iterations must be positive")
        epoch_weighting_cfg = cfg.get("pool", {}).get("epoch_weighting", {})
        self.epoch_weighting_mode = str(epoch_weighting_cfg.get("mode", "uniform"))
        self.epoch_weighting_alpha = float(epoch_weighting_cfg.get("alpha", 0.0))
        self.epoch_weighting_floor = float(epoch_weighting_cfg.get("floor", 0.0))
        if self.epoch_weighting_mode not in {"uniform", "power"}:
            raise ValueError("pool.epoch_weighting.mode must be 'uniform' or 'power'")
        if self.epoch_weighting_mode == "uniform":
            self.view_sampling_weights = None
        else:
            self.view_sampling_weights = pool.epoch_view_weights(
                alpha=self.epoch_weighting_alpha,
                floor=self.epoch_weighting_floor,
            )
        np_balance_cfg = cfg.get("np_balance", {})
        self.np_balance_enabled = bool(np_balance_cfg.get("enabled", False))
        self.np_balance_mode = str(np_balance_cfg.get("mode", "ema_tanh"))
        self.np_ema_decay = float(np_balance_cfg.get("ema_decay", 0.99))
        self.np_cap_multiplier = float(np_balance_cfg.get("cap_multiplier", 3.0))
        self.np_balance_eps = float(np_balance_cfg.get("eps", 1e-8))
        if self.np_balance_enabled and self.np_balance_mode != "ema_tanh":
            raise ValueError("np_balance.mode must be 'ema_tanh'")
        if not 0.0 <= self.np_ema_decay < 1.0:
            raise ValueError("np_balance.ema_decay must be in [0, 1)")
        if self.np_cap_multiplier <= 0.0:
            raise ValueError("np_balance.cap_multiplier must be positive")
        self.balancer = EmaTanhBalancer(
            num_classes,
            enabled=self.np_balance_enabled,
            decay=self.np_ema_decay,
            cap_multiplier=self.np_cap_multiplier,
            eps=self.np_balance_eps,
        )
        self.iterations = int(cfg["distill"]["iterations"])
        self.log_interval = int(cfg["distill"]["log_interval"])
        self.save_interval = int(cfg["distill"]["save_interval"])
        self.batch_real_per_class = int(
            cfg["distill"].get("batch_real_per_class", self.ipc)
        )
        seed = int(cfg["seed"])
        self.dm_generator = torch.Generator().manual_seed(seed)
        self.view_generator = torch.Generator().manual_seed(seed)
        self.net_generator = torch.Generator().manual_seed(seed)
        # Dedicated stream for random prototype assignment so the view/DM
        # streams stay identical to the greedy/nearest runs at the same seed.
        self.assignment_generator = torch.Generator().manual_seed(seed + 7919)
        self.augment = SiameseDiffAugment(
            self.dsa_strategy,
            self.dsa_pad,
            self.dm_generator,
        )
        dist_ready = dist.is_available() and dist.is_initialized()
        self.distributed = dist_ready if distributed is None else bool(distributed)
        if self.distributed and not dist_ready:
            raise RuntimeError("distributed=True requires an initialized process group")
        self.rank = dist.get_rank() if self.distributed else int(rank)
        self.world_size = dist.get_world_size() if self.distributed else int(world_size)
        self.amp_enabled = bool(amp and self.device.type == "cuda")
        self.initialization_medoid_indices = initialization_medoid_indices
        self.image_min, self.image_max = normalized_clamp_bounds(
            image_mean, image_std, self.device
        )

        self.labels = torch.arange(num_classes).repeat_interleave(self.ipc)
        images = self._initialize_images(channel, im_size)
        self.S_init = images.clone()
        self.S = nn.Parameter(images.to(self.device))
        self._target_cache: Dict = {}
        if self.distributed:
            dist.broadcast(self.S.data, src=0)
        if self.optimizer_name == "sgd":
            self.optimizer = torch.optim.SGD(
                [self.S],
                lr=float(cfg["distill"]["image_lr"]),
                momentum=self.image_momentum,
            )
        elif self.optimizer_name == "adam":
            self.optimizer = torch.optim.Adam(
                [self.S],
                lr=float(cfg["distill"]["image_lr"]),
            )
        else:
            raise ValueError("optimizer must be 'sgd' or 'adam'")
        self.scaler = torch.amp.GradScaler(
            device="cuda",
            init_scale=1.0,
            enabled=self.amp_enabled,
        )

    def _initialization_view(self) -> ViewKey:
        initialization = self.cfg["initialization"]
        return self.pool.find_view(
            initialization["target_arch"],
            initialization["target_checkpoint_epoch"],
        )

    def _class_medoid_indices(self) -> List[torch.Tensor]:
        """Per-class medoid index sequences of the initialization view.

        Fixed-count clusterings (kmeans / recursive-bisect hdbscan) store a
        [num_classes, K] tensor; hdbscan_natural stores a variable-length list
        with one tensor per class.  Both are normalized to a list of 1-D long
        tensors of dataset indices.
        """
        if self.initialization_medoid_indices is not None:
            indices = self.initialization_medoid_indices
        else:
            indices = self.targets["views"][self._initialization_view()]["medoid_indices"]
        if torch.is_tensor(indices):
            return [indices[class_idx] for class_idx in range(indices.shape[0])]
        if isinstance(indices, (list, tuple)):
            return [
                torch.as_tensor(class_indices, dtype=torch.long)
                for class_indices in indices
            ]
        raise ValueError(
            "initialization medoid indices must be a tensor or a per-class list"
        )

    def _initialize_images(
        self,
        channel: int,
        im_size: Tuple[int, int],
    ) -> torch.Tensor:
        if self.init_strategy not in {"medoid", "cluster"}:
            images, labels = init_syn_from_real(
                self.dataset,
                self.num_classes,
                self.ipc,
                channel,
                im_size,
                generator=self.dm_generator,
                init=self.init_strategy,
                factor=int(self.cfg.get("factor", 1)),
            )
            self.labels = labels
            return images
        medoids = self._class_medoid_indices()
        if self.init_strategy == "medoid" and len({int(m.numel()) for m in medoids}) != 1:
            raise ValueError(
                "medoid initialization requires a fixed number of prototypes "
                "per class; hdbscan_natural produces variable-length medoid "
                "lists, use init=real or init=cluster instead"
            )
        images = torch.empty(self.num_classes * self.ipc, channel, *im_size)
        for class_idx in range(self.num_classes):
            class_medoids = medoids[class_idx]
            if class_medoids.numel() == 0:
                raise ValueError(
                    f"class {class_idx} has no cluster centers to initialize from"
                )
            if self.init_strategy == "cluster":
                # Cluster-center initialization: sample IPC centers uniformly
                # WITH replacement.  When IPC > #centers repeats are
                # inevitable; when IPC < #centers repeats are still allowed.
                picks = torch.randint(
                    class_medoids.numel(), (self.ipc,), generator=self.dm_generator
                )
                chosen = class_medoids[picks]
            else:
                chosen = class_medoids[: self.ipc]
            for prototype_idx in range(self.ipc):
                dataset_idx = int(chosen[prototype_idx])
                images[class_idx * self.ipc + prototype_idx] = self.dataset[dataset_idx][0]
        return images

    def _target(self, view: ViewKey, class_idx: int) -> Dict[str, torch.Tensor]:
        # 目标在每类每步都会被用到；把 H2D 拷贝结果按 (view, class) 缓存，
        # 避免 20000 步里反复搬运同一批 prototype/mean/std 张量（数值不变）。
        key = (view, int(class_idx))
        staged = self._target_cache.get(key)
        if staged is not None:
            return staged
        target = self.targets["views"][view]
        prototypes = target["prototypes"][class_idx].to(self.device)
        prototype_weights = target.get("prototype_weights")
        if prototype_weights is None:
            # Backward-compatible fallback for hand-built unit-test targets;
            # production caches use the cluster masses from precompute_targets.
            prototype_weights = torch.ones(
                prototypes.shape[0],
                dtype=prototypes.dtype,
                device=self.device,
            )
        else:
            prototype_weights = prototype_weights[class_idx].to(self.device)
        staged = {
            "feature_mean": target["feature_mean"].to(self.device),
            "feature_std": target["feature_std"].to(self.device),
            "class_mean": target["class_means"][class_idx].to(self.device),
            "prototypes": prototypes,
            "prototype_weights": prototype_weights,
        }
        self._target_cache[key] = staged
        return staged

    def _new_dm_network(self) -> nn.Module:
        seed = int(torch.randint(0, 2**31 - 1, (), generator=self.net_generator))
        devices = []
        if self.device.type == "cuda":
            devices = [self.device.index if self.device.index is not None else torch.cuda.current_device()]
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(seed)
            net = get_net(
                self.dm_model,
                self.channel,
                self.num_classes,
                self.im_size,
            ).to(self.device).eval()
        net.requires_grad_(False)
        return net

    def _augment_pair(
        self,
        real_images: torch.Tensor,
        synthetic_images: torch.Tensor,
        *,
        seed: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.use_dsa:
            return real_images, synthetic_images
        if self.diffaug_impl == "official":
            if seed is None:
                seed = int(torch.randint(0, 100000, (), generator=self.dm_generator))
            return (
                diff_augment_official(
                    real_images,
                    self.dsa_strategy,
                    seed=seed,
                    params=self.official_aug_params,
                ),
                diff_augment_official(
                    synthetic_images,
                    self.dsa_strategy,
                    seed=seed,
                    params=self.official_aug_params,
                ),
            )
        if self.diffaug_impl != "local":
            raise ValueError(f"Unknown diffaug_impl: {self.diffaug_impl}")
        params = self.augment.sample(*real_images.shape[-2:])
        return self.augment.apply(real_images, params), self.augment.apply(synthetic_images, params)

    def _augment_synthetic(
        self,
        synthetic_images: torch.Tensor,
        *,
        seed: int | None = None,
    ) -> torch.Tensor:
        """Apply the prototype-branch augmentation to synthetic images.

        For the canonical official DiffAugment path, reusing the DM seed makes
        the prototype branch see the exact same sampled transform as the DM
        branch.  The local implementation samples one differentiable Siamese
        transform for the prototype batch.
        """
        if not self.np_use_dsa:
            return synthetic_images
        if self.diffaug_impl == "official":
            if seed is None:
                seed = int(torch.randint(0, 100000, (), generator=self.dm_generator))
            return diff_augment_official(
                synthetic_images,
                self.dsa_strategy,
                seed=seed,
                params=self.official_aug_params,
            )
        if self.diffaug_impl != "local":
            raise ValueError(f"Unknown diffaug_impl: {self.diffaug_impl}")
        params = self.augment.sample(*synthetic_images.shape[-2:])
        return self.augment.apply(synthetic_images, params)

    @staticmethod
    def _dm_feature_loss(
        real_features: torch.Tensor,
        synthetic_features: torch.Tensor,
    ) -> torch.Tensor:
        return (real_features.mean(dim=0) - synthetic_features.mean(dim=0)).pow(2).sum()

    def _dm_class_loss(
        self,
        net: nn.Module,
        class_idx: int,
        real_images: torch.Tensor,
        augment_seed: int | None,
    ) -> torch.Tensor:
        start = class_idx * self.ipc
        synthetic_images = self.S[start:start + self.ipc]
        real_images, synthetic_images = self._augment_pair(
            real_images.to(self.device),
            synthetic_images,
            seed=augment_seed,
        )
        real_features = self.pool.forward_embed(net, real_images).detach()
        synthetic_features = self.pool.forward_embed(net, synthetic_images)
        return self._dm_feature_loss(real_features, synthetic_features)

    def _dm_losses_batched(
        self,
        net: nn.Module,
        owned_classes: List[int],
        real_by_class: Dict[int, torch.Tensor],
        augment_seeds: List,
    ) -> torch.Tensor:
        """各类 DM loss（[len(owned_classes)]），真实/合成两路前向各合并为一次。

        增强仍按类用各自的 seed 逐类施加（采样到的变换与逐类循环完全一致），
        前向在拼接后的大 batch 上跑一次，逐类损失在对应特征切片上用不变的
        ``_dm_feature_loss`` 计算——与逐类循环的唯一差异是卷积/矩阵核在
        不同 batch 形状下的浮点重结合误差。
        """
        real_augs: List[torch.Tensor] = []
        syn_augs: List[torch.Tensor] = []
        for class_idx in owned_classes:
            real_images, synthetic_images = self._augment_pair(
                real_by_class[class_idx].to(self.device),
                self.S[class_idx * self.ipc:(class_idx + 1) * self.ipc],
                seed=augment_seeds[class_idx],
            )
            real_augs.append(real_images)
            syn_augs.append(synthetic_images)
        real_features = self.pool.forward_embed(net, torch.cat(real_augs)).detach()
        synthetic_features = self.pool.forward_embed(net, torch.cat(syn_augs))
        batch_real = int(real_augs[0].shape[0])
        losses = [
            self._dm_feature_loss(
                real_features[i * batch_real:(i + 1) * batch_real],
                synthetic_features[i * self.ipc:(i + 1) * self.ipc],
            )
            for i in range(len(owned_classes))
        ]
        return torch.stack(losses)

    def _centroid_class_loss(
        self,
        view: ViewKey,
        class_idx: int,
        augment_seed: int | None = None,
    ) -> torch.Tensor:
        start = class_idx * self.ipc
        images = self.S[start:start + self.ipc]
        images = self._augment_synthetic(images, seed=augment_seed)
        target = self._target(view, class_idx)
        features = self.pool.forward_embed(self.pool.get(view), images)
        # Normalize in this view's fixed real-data coordinate system.
        features = (features - target["feature_mean"]) / target["feature_std"]
        return prototype_matching_loss(
            self.prototype_matching,
            features,
            target["prototypes"],
            prototype_weights=target["prototype_weights"],
            generator=self.assignment_generator,
            ot_epsilon=self.prototype_ot_epsilon,
            ot_iterations=self.prototype_ot_iterations,
        )

    @property
    def is_rank0(self) -> bool:
        return self.rank == 0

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

    def _owns_class(self, class_idx: int) -> bool:
        return (not self.distributed) or (class_idx % self.world_size == self.rank)

    def _backward(self, loss: torch.Tensor) -> None:
        if self.scaler.is_enabled():
            self.scaler.scale(loss).backward()
        else:
            loss.backward()

    def _balanced_np_loss(self, raw_np_loss: torch.Tensor) -> torch.Tensor:
        return self.balancer.apply(raw_np_loss)

    def _update_np_ema(self, dm_total: float, np_total: float) -> None:
        self.balancer.update(dm_total, np_total)

    def _loss_normalizer(self) -> float:
        return float(self.num_classes) if self.loss_reduction == "mean" else 1.0

    def _sync_distributed_step(self, *totals: float) -> tuple[float, ...]:
        if not self.distributed:
            return tuple(totals)
        if self.S.grad is None:
            self.S.grad = torch.zeros_like(self.S)
        dist.all_reduce(self.S.grad, op=dist.ReduceOp.SUM)
        reduced = torch.tensor(totals, dtype=torch.float64, device=self.device)
        dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
        return tuple(float(value) for value in reduced.tolist())

    def _optimizer_step(self) -> None:
        if self.scaler.is_enabled():
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()
        if self.image_min is not None and self.image_max is not None:
            with torch.no_grad():
                self.S.copy_(clamp_to_valid_range(self.S, self.image_min, self.image_max))

    def save_syn(self, path: str, iteration: int) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save(
            {
                "images": self.S.detach().cpu(),
                "labels": self.labels,
                "iteration": iteration,
                "config": self.cfg,
            },
            path,
        )

    def run(self, save_dir: str) -> tuple[str, List[dict]]:
        os.makedirs(save_dir, exist_ok=True)
        history: List[dict] = []
        started = time.time()
        writer = (
            create_summary_writer(os.path.join(save_dir, "tensorboard"))
            if self.is_rank0
            else None
        )
        try:
            for iteration in range(1, self.iterations + 1):
                with nvtx_range("capm.dm_net_init"):
                    dm_net = self._new_dm_network()
                with nvtx_range("capm.real_batch"):
                    real_by_class = real_batch_per_class(
                        self.dataset,
                        self.num_classes,
                        self.batch_real_per_class,
                        generator=self.dm_generator,
                        device=self.device,
                    )
                with nvtx_range("capm.sample_views"):
                    sampled_views = self.pool.sample_views(
                        self.num_classes,
                        self.view_generator,
                        weights=self.view_sampling_weights,
                    )
                augment_seeds = [None] * self.num_classes
                if self.use_dsa and self.diffaug_impl == "official":
                    augment_seeds = [
                        int(torch.randint(0, 100000, (), generator=self.dm_generator))
                        for _ in range(self.num_classes)
                    ]
                self.optimizer.zero_grad(set_to_none=True)
                normalizer = self._loss_normalizer()
                owned_classes = [
                    class_idx
                    for class_idx in range(self.num_classes)
                    if self._owns_class(class_idx)
                ]
                if owned_classes:
                    # DM：逐类增强（seed 与逐类循环一致）后拼成大 batch 一次前向，
                    # 与逐类循环仅差卷积核在不同 batch 形状下的浮点重结合误差。
                    with nvtx_range("capm.dm_loss"):
                        dm_losses = self._dm_losses_batched(
                            dm_net, owned_classes, real_by_class, augment_seeds
                        )
                    # NP：各类采样到的 view 网络不同，无法合批，仍逐类前向；
                    # balancer.apply 逐元素作用，stack 后一次调用与逐类调用等价。
                    with nvtx_range("capm.np_loss"):
                        np_raw = torch.stack(
                            [
                                self._centroid_class_loss(
                                    sampled_views[class_idx],
                                    class_idx,
                                    augment_seed=augment_seeds[class_idx],
                                )
                                for class_idx in owned_classes
                            ]
                        )
                    np_balanced = self._balanced_np_loss(np_raw)
                    # 单次反向：梯度与各 loss 逐一 backward 的累加仅差浮点重结合。
                    with nvtx_range("capm.backward"):
                        self._backward(
                            (dm_losses.sum() + self.lambda_np * np_balanced.sum())
                            / normalizer
                        )
                    # 每步一次 D2H 同步取总量（旧实现为每类 3 次 float()）。
                    dm_total, np_raw_total, np_balanced_total = (
                        torch.stack(
                            [dm_losses.sum(), np_raw.sum(), np_balanced.sum()]
                        )
                        .detach()
                        .double()
                        .cpu()
                        .tolist()
                    )
                else:
                    # 该 rank 本轮不拥有任何类（distributed 边缘），仍需参与
                    # all_reduce，反向一个零损失保持梯度张量存在。
                    self._backward(self.S.sum() * 0.0)
                    dm_total = 0.0
                    np_raw_total = 0.0
                    np_balanced_total = 0.0
                with nvtx_range("capm.sync"):
                    dm_total, np_raw_total, np_balanced_total = self._sync_distributed_step(
                        dm_total,
                        np_raw_total,
                        np_balanced_total,
                    )
                with nvtx_range("capm.optimizer_step"):
                    self._optimizer_step()
                self._update_np_ema(dm_total, np_raw_total)

                record = {
                    "iter": iteration,
                    "loss": (
                        dm_total + self.lambda_np * np_balanced_total
                    ) / normalizer,
                    "l_dm": dm_total / normalizer,
                    "l_np": np_balanced_total / normalizer,
                    "l_np_raw": np_raw_total / normalizer,
                    "l_centroid": np_balanced_total / normalizer,
                    "l_centroid_raw": np_raw_total / normalizer,
                    "views": [self.pool.view_name(view) for view in sampled_views],
                }
                if self.np_balance_enabled:
                    record.update(
                        {
                            "np_balance_dm_ema": self.dm_ema,
                            "np_balance_np_ema": self.np_ema,
                        }
                    )
                if self.is_rank0:
                    history.append(record)
                    add_history_record(writer, record, prefix="capm")
                if self.is_rank0 and (iteration == 1 or iteration % self.log_interval == 0):
                    print(
                        f"[capm {iteration}/{self.iterations}] "
                        f"loss={record['loss']:.4f} "
                        f"l_dm={record['l_dm']:.4f} "
                        f"l_np={record['l_np']:.4f}"
                    )
                    if self.np_balance_enabled:
                        print(
                            f"[capm] l_np_raw={record['l_np_raw']:.4f} "
                            f"dm_ema={self.dm_ema:.4f} np_ema={self.np_ema:.4f}"
                        )
                    if writer is not None:
                        writer.flush()
                if self.is_rank0 and iteration % self.save_interval == 0:
                    self.save_syn(os.path.join(save_dir, f"syn_iter{iteration}.pt"), iteration)

            final_path = os.path.join(save_dir, "syn_final.pt")
            if self.is_rank0:
                self.save_syn(final_path, self.iterations)
                with open(os.path.join(save_dir, "history.json"), "w", encoding="utf-8") as file:
                    json.dump(history, file, ensure_ascii=False, indent=1)
                print(f"[capm] complete, seconds={time.time() - started:.1f}, path={final_path}")
            if self.distributed:
                dist.barrier()
            return final_path, history
        finally:
            if writer is not None:
                writer.flush()
                writer.close()
