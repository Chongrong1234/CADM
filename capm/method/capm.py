"""DM-first centroid/prototype-regularized dataset distillation.

除蒸馏引擎 CAPMDistiller 外，本模块还承载 CAPM 的共享编排（init checkpoint /
embedder pool / targets / 初始化 medoids），供 scripts/run_capm.py（DDP 入口）
与注册适配器 CAPM（单进程，统一 registry）共用。
"""

import fcntl
import json
import os
import time
from contextlib import contextmanager
from typing import Any, Dict, List, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from loss.capm import (
    EmaTanhBalancer,
    batched_greedy_prototype_loss,
    classification_ce_loss,
    classification_cos_margin_loss,
    prototype_matching_loss,
    relational_gram_loss,
)
from model.embedder_pool import EmbedderPool, ViewKey
from model.nets import get_net
from registry import register_method
from utils.capm_targets import precompute_targets
from utils.diffaugment import (
    DiffAugmentParams,
    diff_augment_official,
    sample_augment_token,
)
from utils.evaluate import train_net
from utils.profiling import nvtx_range
from utils.tensorboard_logging import add_history_record, create_summary_writer

from .base import BaseDistiller
from .common import (
    clamp_to_valid_range,
    init_syn_from_real,
    normalized_clamp_bounds,
    real_batch_per_class,
)
from .gradient_matching import SiameseDiffAugment
from .idc import MultiFormation


def capm_effective_ipc(cfg: dict) -> int:
    """Number of decoded synthetic images represented by one CAPM artifact.

    ``ipc`` remains the number of learnable base images.  IDC-style factor
    decoding expands each base image into ``factor²`` full-resolution crops;
    the base prototype bank is expanded in-memory by the same factor so
    greedy matching remains one-to-one over decoded images.
    """
    base_ipc = int(cfg["ipc"])
    factor = int(cfg.get("factor", 1))
    if factor < 1:
        raise ValueError("CAPM factor must be at least 1")
    return base_ipc * factor * factor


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
        self.factor = int(cfg.get("factor", 1))
        if self.factor < 1:
            raise ValueError("CAPM factor must be at least 1")
        self.effective_ipc = self.ipc * self.factor * self.factor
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
        # official DiffAugment 下 NP 分支的合成图增强与 DM 分支同 seed、逐位一致，
        # 可直接复用 DM 的增强结果；local 实现各自采样（不可复用）；无增强时
        # 两者都是恒等（可复用）。
        self.np_reuses_dm_augmented = (not self.use_dsa) or self.diffaug_impl == "official"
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
        # cls_loss：可选的第三项跨架构分类质心判别损失，默认关闭。关闭时不产生
        # 任何额外计算/RNG 消耗（run() 整段跳过），蒸馏行为与无此特性时一致。
        cls_loss_cfg = cfg.get("cls_loss", {})
        self.cls_loss_enabled = bool(cls_loss_cfg.get("enabled", False))
        self.cls_mode = str(cls_loss_cfg.get("mode", "ce"))
        self.lambda_cls = float(cls_loss_cfg.get("lambda_cls", 1.0))
        self.cls_margin = float(cls_loss_cfg.get("margin", 0.2))
        # normalize_features：仅 ce 模式生效——true 时先 L2 归一化 raw 特征再过
        # fc（单位球面线性判别，消除"增大模长降 CE"的作弊路径）；cos_margin
        # 内部天然已归一化，此键对其无作用。缺省 false 保持既有行为。
        self.cls_normalize_features = cls_loss_cfg.get("normalize_features", False)
        if not isinstance(self.cls_normalize_features, bool):
            raise ValueError("cls_loss.normalize_features must be a bool")
        cls_balance_cfg = cls_loss_cfg.get("balance", {})
        self.cls_balance_enabled = bool(cls_balance_cfg.get("enabled", True))
        self.cls_balance_mode = str(cls_balance_cfg.get("mode", "ema_tanh"))
        self.cls_ema_decay = float(cls_balance_cfg.get("ema_decay", 0.99))
        self.cls_cap_multiplier = float(cls_balance_cfg.get("cap_multiplier", 3.0))
        self.cls_balance_eps = float(cls_balance_cfg.get("eps", 1e-8))
        if self.cls_loss_enabled:
            if self.cls_mode not in {"ce", "cos_margin"}:
                raise ValueError("cls_loss.mode must be 'ce' or 'cos_margin'")
            if self.lambda_cls <= 0.0:
                raise ValueError("cls_loss.lambda_cls must be positive")
            if self.cls_margin <= 0.0:
                raise ValueError("cls_loss.margin must be positive")
            if self.cls_balance_enabled and self.cls_balance_mode != "ema_tanh":
                raise ValueError("cls_loss.balance.mode must be 'ema_tanh'")
            if not 0.0 <= self.cls_ema_decay < 1.0:
                raise ValueError("cls_loss.balance.ema_decay must be in [0, 1)")
            if self.cls_cap_multiplier <= 0.0:
                raise ValueError("cls_loss.balance.cap_multiplier must be positive")
            # cls_loss 依赖各视角网络的分类头（fc 行向量即分类质心）；结构性
            # 契约直接验证，不静默降级。
            for view, net in self.pool.nets.items():
                get_last_layer = getattr(net, "get_last_layer", None)
                classifier = get_last_layer() if callable(get_last_layer) else None
                if (
                    not isinstance(classifier, nn.Linear)
                    or classifier.weight.shape[0] != num_classes
                ):
                    raise ValueError(
                        "cls_loss requires every pool net to expose get_last_layer() "
                        f"returning an nn.Linear with {num_classes} classes; "
                        f"view {self.pool.view_name(view)} does not"
                    )
        self.cls_balancer = EmaTanhBalancer(
            num_classes,
            enabled=self.cls_loss_enabled and self.cls_balance_enabled,
            decay=self.cls_ema_decay,
            cap_multiplier=self.cls_cap_multiplier,
            eps=self.cls_balance_eps,
        )
        # rel_loss：可选的第四项跨视角关系一致性损失（Gram 对齐）——约束同一批
        # 合成图在任意两个教师视角下的两两余弦相似度结构一致。默认关闭；关闭时
        # 不产生任何额外计算/RNG 消耗（run() 整段跳过），蒸馏行为与现状逐位一致。
        rel_loss_cfg = cfg.get("rel_loss", {})
        self.rel_loss_enabled = bool(rel_loss_cfg.get("enabled", False))
        self.lambda_rel = float(rel_loss_cfg.get("lambda_rel", 1.0))
        self.rel_pairs_per_step = int(rel_loss_cfg.get("pairs_per_step", 1))
        rel_balance_cfg = rel_loss_cfg.get("balance", {})
        self.rel_balance_enabled = bool(rel_balance_cfg.get("enabled", True))
        self.rel_balance_mode = str(rel_balance_cfg.get("mode", "ema_tanh"))
        self.rel_ema_decay = float(rel_balance_cfg.get("ema_decay", 0.99))
        self.rel_cap_multiplier = float(rel_balance_cfg.get("cap_multiplier", 3.0))
        self.rel_balance_eps = float(rel_balance_cfg.get("eps", 1e-8))
        if self.rel_loss_enabled:
            if self.lambda_rel <= 0.0:
                raise ValueError("rel_loss.lambda_rel must be positive")
            if self.rel_pairs_per_step <= 0:
                raise ValueError("rel_loss.pairs_per_step must be a positive integer")
            if self.rel_balance_enabled and self.rel_balance_mode != "ema_tanh":
                raise ValueError("rel_loss.balance.mode must be 'ema_tanh'")
            if not 0.0 <= self.rel_ema_decay < 1.0:
                raise ValueError("rel_loss.balance.ema_decay must be in [0, 1)")
            if self.rel_cap_multiplier <= 0.0:
                raise ValueError("rel_loss.balance.cap_multiplier must be positive")
            # 每步无放回采样 2*pairs_per_step 个互异视角；视角数不足是结构性
            # 违约，直接报错而不静默降级（如重复采样）。
            if 2 * self.rel_pairs_per_step > len(self.pool.views):
                raise ValueError(
                    "rel_loss.pairs_per_step requires at least "
                    f"{2 * self.rel_pairs_per_step} pool views, "
                    f"got {len(self.pool.views)}"
                )
        # num_classes=1：balancer 内部除法为恒等，update 时显式传入
        # dm_total/num_classes，dm_ema 因此跟踪 per-class DM 均值，
        # 与 NP/cls 平衡器同一参照尺度。
        self.rel_balancer = EmaTanhBalancer(
            1,
            enabled=self.rel_loss_enabled and self.rel_balance_enabled,
            decay=self.rel_ema_decay,
            cap_multiplier=self.rel_cap_multiplier,
            eps=self.rel_balance_eps,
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
        self.decoder = MultiFormation(
            self.factor,
            "single",
            self.im_size,
            0.0,
            self.dm_generator,
        )
        # Dedicated stream for random prototype assignment so the view/DM
        # streams stay identical to the greedy/nearest runs at the same seed.
        self.assignment_generator = torch.Generator().manual_seed(seed + 7919)
        # Dedicated stream for rel_loss view-pair sampling so the DM/view/augment
        # streams stay identical to runs with rel_loss disabled at the same seed.
        self.rel_generator = torch.Generator().manual_seed(seed + 15485863)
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
        if self.factor > 1:
            # Keep the teacher bank at the canonical base IPC for a clean
            # parameterization ablation, while giving each decoded quadrant a
            # corresponding prototype slot for matching.
            repeat = self.factor * self.factor
            prototypes = prototypes.repeat_interleave(repeat, dim=0)
            prototype_weights = prototype_weights.repeat_interleave(repeat) / repeat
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
            # 预采样一次 token 传给两次调用：与两次调用各自内部采样逐位一致
            # （同 seed 必得同 token，见 utils.diffaugment.sample_augment_token），
            # 每对省一次 GPU→CPU 同步。
            token = sample_augment_token(
                self.dsa_strategy, seed, self.official_aug_params, real_images.device
            )
            return (
                diff_augment_official(
                    real_images,
                    self.dsa_strategy,
                    seed=seed,
                    params=self.official_aug_params,
                    token=token,
                ),
                diff_augment_official(
                    synthetic_images,
                    self.dsa_strategy,
                    seed=seed,
                    params=self.official_aug_params,
                    token=token,
                ),
            )
        if self.diffaug_impl != "local":
            raise ValueError(f"Unknown diffaug_impl: {self.diffaug_impl}")
        params = self.augment.sample(*real_images.shape[-2:])
        return self.augment.apply(real_images, params), self.augment.apply(synthetic_images, params)

    def _decoded_class_images(self, class_idx: int) -> torch.Tensor:
        """Decode one learnable class block into full-resolution images."""
        start = class_idx * self.ipc
        images = self.S[start : start + self.ipc]
        if self.factor == 1:
            return images
        labels = self.labels[start : start + self.ipc].to(images.device)
        decoded, _ = self.decoder.decode(images, labels, bound=-1)
        return decoded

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
        synthetic_images = self._decoded_class_images(class_idx)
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
    ) -> tuple[torch.Tensor, List[torch.Tensor]]:
        """各类 DM loss（[len(owned_classes)]），真实/合成两路前向各合并为一次。

        返回 ``(losses, syn_augs)``：``syn_augs`` 是各类增强后的合成图。
        official DiffAugment（或无增强）下它与 ``_augment_synthetic`` 同 seed
        重算的结果逐位一致，NP 分支直接复用，省掉每类一遍重复的增强计算。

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
                self._decoded_class_images(class_idx),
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
                synthetic_features[
                    i * self.effective_ipc : (i + 1) * self.effective_ipc
                ],
            )
            for i in range(len(owned_classes))
        ]
        return torch.stack(losses), syn_augs

    def _centroid_class_features(
        self,
        view: ViewKey,
        class_idx: int,
        augment_seed: int | None = None,
        augmented_images: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """合成图在该 view 下归一化后的特征（不含匹配损失）。"""
        if augmented_images is None:
            images = self._decoded_class_images(class_idx)
            images = self._augment_synthetic(images, seed=augment_seed)
        else:
            # 调用方保证与 _augment_synthetic 同 seed 的输出逐位一致
            # （official DiffAugment 或无增强，见 self.np_reuses_dm_augmented）。
            images = augmented_images
        target = self._target(view, class_idx)
        features = self.pool.forward_embed(self.pool.get(view), images)
        # Normalize in this view's fixed real-data coordinate system.
        return (features - target["feature_mean"]) / target["feature_std"]

    def _centroid_class_loss(
        self,
        view: ViewKey,
        class_idx: int,
        augment_seed: int | None = None,
        augmented_images: torch.Tensor | None = None,
    ) -> torch.Tensor:
        target = self._target(view, class_idx)
        features = self._centroid_class_features(
            view, class_idx, augment_seed, augmented_images
        )
        return prototype_matching_loss(
            self.prototype_matching,
            features,
            target["prototypes"],
            prototype_weights=target["prototype_weights"],
            generator=self.assignment_generator,
            ot_epsilon=self.prototype_ot_epsilon,
            ot_iterations=self.prototype_ot_iterations,
        )

    def _np_losses_greedy_batched(
        self,
        sampled_views: List[ViewKey],
        owned_classes: List[int],
        augment_seeds: List,
        syn_augs: List[torch.Tensor],
    ) -> torch.Tensor:
        """greedy 模式的各类 NP 损失（[len(owned_classes)]）。

        前向仍逐类进行（各类采样到的 view 网络不同，无法合批）；跨类合并的
        是 masked-argmin 选择循环——纯整数/索引操作，与逐类
        greedy_prototype_loss 逐位一致，省掉每步 ipc×num_classes 量级的
        小 kernel 发射。原型数逐类不一致（如 hdbscan_natural targets）时
        回退逐类调用，行为与原实现相同。
        """
        features_list: List[torch.Tensor] = []
        prototypes_list: List[torch.Tensor] = []
        for i, class_idx in enumerate(owned_classes):
            view = sampled_views[class_idx]
            features_list.append(
                self._centroid_class_features(
                    view,
                    class_idx,
                    augment_seed=augment_seeds[class_idx],
                    augmented_images=(
                        syn_augs[i] if self.np_reuses_dm_augmented else None
                    ),
                )
            )
            prototypes_list.append(self._target(view, class_idx)["prototypes"])
        num_items = int(features_list[0].shape[0])
        uniform = all(
            int(features.shape[0]) == num_items
            and int(prototypes.shape[0]) == num_items
            for features, prototypes in zip(features_list, prototypes_list)
        )
        if uniform:
            return batched_greedy_prototype_loss(features_list, prototypes_list)
        return torch.stack(
            [
                prototype_matching_loss(
                    self.prototype_matching,
                    features,
                    prototypes,
                    generator=self.assignment_generator,
                )
                for features, prototypes in zip(features_list, prototypes_list)
            ]
        )

    def _cls_class_loss(
        self,
        view: ViewKey,
        class_idx: int,
        augment_seed: int | None = None,
        augmented_images: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """该类合成图在采样视角下的分类质心判别损失（forward_embed 的 raw 特征）。

        取图方式与 ``_centroid_class_features`` 完全一致：official DiffAugment
        （或无增强）下复用 DM 分支同 seed 的增强结果，否则按
        ``augment_seeds[class_idx]`` 走 ``_augment_synthetic`` 重算。
        """
        if augmented_images is None:
            images = self._decoded_class_images(class_idx)
            images = self._augment_synthetic(images, seed=augment_seed)
        else:
            images = augmented_images
        net = self.pool.get(view)
        features = self.pool.forward_embed(net, images)
        classifier = net.get_last_layer()
        labels = torch.full(
            (images.shape[0],), class_idx, dtype=torch.long, device=images.device
        )
        if self.cls_mode == "ce":
            if self.cls_normalize_features:
                features = F.normalize(features, dim=-1)
            return classification_ce_loss(classifier(features), labels)
        return classification_cos_margin_loss(
            features, classifier.weight, labels, self.cls_margin
        )

    def _rel_pair_losses(
        self,
        owned_classes: List[int],
        augment_seeds: List,
        syn_augs: List[torch.Tensor],
    ) -> torch.Tensor:
        """Per-pair cross-view relational (Gram alignment) losses.

        取图逻辑与 ``_cls_class_loss`` 完全一致：official DiffAugment（或无
        增强）下复用 DM 分支同 seed 的增强结果 ``syn_augs``，否则按
        ``augment_seeds[class_idx]`` 走 ``_augment_synthetic``；按类序 cat 成
        [N, C, H, W]，梯度通路由 syn_augs 保留到 self.S。视角对用专用
        ``rel_generator`` 从 pool.views 均匀无放回采样（2*pairs_per_step 个
        互异视角依次两两配对）；每对取两视角的 raw 特征（不做 target 标准化
        ——Gram 在余弦空间，尺度无关）计算 ``relational_gram_loss``。
        返回 [pairs_per_step]。
        """
        images = [
            syn_augs[i]
            if self.np_reuses_dm_augmented
            else self._augment_synthetic(
                self._decoded_class_images(class_idx), seed=augment_seeds[class_idx]
            )
            for i, class_idx in enumerate(owned_classes)
        ]
        batch = torch.cat(images)
        views = self.pool.views
        picks = torch.randperm(
            len(views), generator=self.rel_generator
        )[: 2 * self.rel_pairs_per_step]
        pair_losses = []
        for pair_idx in range(self.rel_pairs_per_step):
            view_a = views[int(picks[2 * pair_idx])]
            view_b = views[int(picks[2 * pair_idx + 1])]
            features_a = self.pool.forward_embed(self.pool.get(view_a), batch)
            features_b = self.pool.forward_embed(self.pool.get(view_b), batch)
            pair_losses.append(relational_gram_loss(features_a, features_b))
        return torch.stack(pair_losses)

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

    def expanded_artifact(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the evaluation artifact (decoded images and class labels)."""
        if self.factor == 1:
            return self.S.detach().cpu(), self.labels.detach().cpu()
        images = []
        labels = []
        with torch.no_grad():
            for class_idx in range(self.num_classes):
                decoded = self._decoded_class_images(class_idx)
                images.append(decoded.detach().cpu())
                labels.append(
                    torch.full(
                        (decoded.shape[0],),
                        class_idx,
                        dtype=torch.long,
                    )
                )
        return torch.cat(images), torch.cat(labels)

    def save_syn(self, path: str, iteration: int, *, expand: bool = False) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        if expand:
            saved_images, saved_labels = self.expanded_artifact()
        else:
            saved_images = self.S.detach().cpu()
            saved_labels = self.labels.detach().cpu()
        torch.save(
            {
                "images": saved_images,
                "labels": saved_labels,
                "iteration": iteration,
                "config": self.cfg,
                "base_ipc": self.ipc,
                "factor": self.factor,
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
                        dm_losses, syn_augs = self._dm_losses_batched(
                            dm_net, owned_classes, real_by_class, augment_seeds
                        )
                    # NP：各类采样到的 view 网络不同，前向仍逐类；greedy 模式下
                    # 跨类共享 masked-argmin 选择循环（与逐类调用逐位一致）。
                    # balancer.apply 逐元素作用，stack 后一次调用与逐类调用等价。
                    # official DiffAugment 下直接复用 DM 分支的增强结果（逐位一致），
                    # 省掉每类一遍重复增强。
                    with nvtx_range("capm.np_loss"):
                        if self.prototype_matching == "greedy":
                            np_raw = self._np_losses_greedy_batched(
                                sampled_views, owned_classes, augment_seeds, syn_augs
                            )
                        else:
                            np_raw = torch.stack(
                                [
                                    self._centroid_class_loss(
                                        sampled_views[class_idx],
                                        class_idx,
                                        augment_seed=augment_seeds[class_idx],
                                        augmented_images=(
                                            syn_augs[i]
                                            if self.np_reuses_dm_augmented
                                            else None
                                        ),
                                    )
                                    for i, class_idx in enumerate(owned_classes)
                                ]
                            )
                    np_balanced = self._balanced_np_loss(np_raw)
                    # cls_loss：可选第三项（跨架构分类质心判别）。disabled 时整段
                    # 跳过，不消耗任何额外 RNG/计算，总损失表达式与此前逐位一致。
                    if self.cls_loss_enabled:
                        with nvtx_range("capm.cls_loss"):
                            cls_raw = torch.stack(
                                [
                                    self._cls_class_loss(
                                        sampled_views[class_idx],
                                        class_idx,
                                        augment_seed=augment_seeds[class_idx],
                                        augmented_images=(
                                            syn_augs[i]
                                            if self.np_reuses_dm_augmented
                                            else None
                                        ),
                                    )
                                    for i, class_idx in enumerate(owned_classes)
                                ]
                            )
                        cls_balanced = self.cls_balancer.apply(cls_raw)
                    # rel_loss：可选第四项（跨视角关系一致性 / Gram 对齐）。
                    # disabled 时整段跳过，不消耗任何额外 RNG/计算/通信，
                    # 总损失表达式与此前逐位一致。
                    if self.rel_loss_enabled:
                        with nvtx_range("capm.rel_loss"):
                            rel_raw = self._rel_pair_losses(
                                owned_classes, augment_seeds, syn_augs
                            )
                        rel_balanced = self.rel_balancer.apply(rel_raw)
                    # 单次反向：梯度与各 loss 逐一 backward 的累加仅差浮点重结合。
                    total_loss = dm_losses.sum() + self.lambda_np * np_balanced.sum()
                    if self.cls_loss_enabled:
                        total_loss = total_loss + self.lambda_cls * cls_balanced.sum()
                    if self.rel_loss_enabled:
                        total_loss = total_loss + self.lambda_rel * rel_balanced.sum()
                    with nvtx_range("capm.backward"):
                        self._backward(total_loss / normalizer)
                    # 每步一次 D2H 同步取总量（旧实现为每类 3 次 float()）。
                    # 栈内顺序固定为 dm/np_raw/np_balanced（+cls raw/balanced）
                    # （+rel raw/balanced），disabled 的项不进栈；取值与原逐键
                    # 解包的浮点结果逐位一致。
                    totals_tensors = [
                        dm_losses.sum(),
                        np_raw.sum(),
                        np_balanced.sum(),
                    ]
                    if self.cls_loss_enabled:
                        totals_tensors.extend([cls_raw.sum(), cls_balanced.sum()])
                    if self.rel_loss_enabled:
                        totals_tensors.extend([rel_raw.sum(), rel_balanced.sum()])
                    totals = (
                        torch.stack(totals_tensors).detach().double().cpu().tolist()
                    )
                    dm_total = totals[0]
                    np_raw_total = totals[1]
                    np_balanced_total = totals[2]
                    cls_raw_total = 0.0
                    cls_balanced_total = 0.0
                    rel_raw_total = 0.0
                    rel_balanced_total = 0.0
                    cursor = 3
                    if self.cls_loss_enabled:
                        cls_raw_total = totals[cursor]
                        cls_balanced_total = totals[cursor + 1]
                        cursor += 2
                    if self.rel_loss_enabled:
                        rel_raw_total = totals[cursor]
                        rel_balanced_total = totals[cursor + 1]
                else:
                    # 该 rank 本轮不拥有任何类（distributed 边缘），仍需参与
                    # all_reduce，反向一个零损失保持梯度张量存在。
                    self._backward(self.S.sum() * 0.0)
                    dm_total = 0.0
                    np_raw_total = 0.0
                    np_balanced_total = 0.0
                    cls_raw_total = 0.0
                    cls_balanced_total = 0.0
                    rel_raw_total = 0.0
                    rel_balanced_total = 0.0
                with nvtx_range("capm.sync"):
                    # cls/rel 只多同步各自的 raw 总量（供 EMA 与 l_*_raw，语义同
                    # NP）；balanced 总量是本地日志值：单进程精确，DDP 下记录中
                    # l_cls/l_rel/loss 的对应部分仅含本 rank 拥有的类。
                    # rel 的视角对由各 rank 同 seed 的 rel_generator 采样，天然一致。
                    sync_totals = [dm_total, np_raw_total, np_balanced_total]
                    if self.cls_loss_enabled:
                        sync_totals.append(cls_raw_total)
                    if self.rel_loss_enabled:
                        sync_totals.append(rel_raw_total)
                    sync_totals = list(self._sync_distributed_step(*sync_totals))
                    dm_total, np_raw_total, np_balanced_total = sync_totals[:3]
                    cursor = 3
                    if self.cls_loss_enabled:
                        cls_raw_total = sync_totals[cursor]
                        cursor += 1
                    if self.rel_loss_enabled:
                        rel_raw_total = sync_totals[cursor]
                with nvtx_range("capm.optimizer_step"):
                    self._optimizer_step()
                self._update_np_ema(dm_total, np_raw_total)
                if self.cls_loss_enabled:
                    # 与 NP 同一约定：类求和总量 / num_classes 得 per-class mean。
                    self.cls_balancer.update(dm_total, cls_raw_total)
                if self.rel_loss_enabled:
                    # rel_balancer 的 num_classes=1（内部除法恒等）：显式除以
                    # num_classes，dm_ema 与 NP/cls 平衡器同为 per-class DM
                    # 均值尺度；rel_raw_total 是 pairs_per_step 个 pair 的求和。
                    self.rel_balancer.update(
                        dm_total / self.num_classes, rel_raw_total
                    )

                loss_total = dm_total + self.lambda_np * np_balanced_total
                if self.cls_loss_enabled:
                    loss_total += self.lambda_cls * cls_balanced_total
                if self.rel_loss_enabled:
                    loss_total += self.lambda_rel * rel_balanced_total
                record = {
                    "iter": iteration,
                    "loss": loss_total / normalizer,
                    "l_dm": dm_total / normalizer,
                    "l_np": np_balanced_total / normalizer,
                    "l_np_raw": np_raw_total / normalizer,
                    "l_centroid": np_balanced_total / normalizer,
                    "l_centroid_raw": np_raw_total / normalizer,
                    "views": [self.pool.view_name(view) for view in sampled_views],
                }
                if self.cls_loss_enabled:
                    record["l_cls"] = cls_balanced_total / normalizer
                    record["l_cls_raw"] = cls_raw_total / normalizer
                    if self.cls_balance_enabled:
                        record["cls_balance_cls_ema"] = self.cls_balancer.np_ema
                if self.rel_loss_enabled:
                    record["l_rel"] = rel_balanced_total / normalizer
                    record["l_rel_raw"] = rel_raw_total / normalizer
                    if self.rel_balance_enabled:
                        record["rel_balance_rel_ema"] = self.rel_balancer.np_ema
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
                    log_line = (
                        f"[capm {iteration}/{self.iterations}] "
                        f"loss={record['loss']:.4f} "
                        f"l_dm={record['l_dm']:.4f} "
                        f"l_np={record['l_np']:.4f}"
                    )
                    if self.cls_loss_enabled:
                        log_line += f" l_cls={record['l_cls']:.4f}"
                    if self.rel_loss_enabled:
                        log_line += f" l_rel={record['l_rel']:.4f}"
                    print(log_line)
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
                # Evaluation consumes the decoded artifact, so factor>1 runs
                # report the effective IPC (base IPC × factor²).
                self.save_syn(final_path, self.iterations, expand=True)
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


# ---------------------------------------------------------------------------
# 共享编排：init checkpoint → embedder pool → targets 预计算 → 初始化 medoids。
# 逻辑自 scripts/run_capm.py 原样迁入，供其（DDP 入口）与注册适配器 CAPM
# （单进程）共用；唯一行为修正是 initialization.ckpt_dir / cache_path 为 None
# 时显式回退 pool.ckpt_dir / 默认缓存路径（配合 config/methods/capm.yaml 的
# null 默认值——此前靠 .get(key, default) 缺键回退，键存在但为 None 时会崩）。
# ---------------------------------------------------------------------------


def precompute_targets_rank0_first(
    *,
    distributed: bool,
    rank: int,
    pool,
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
):
    if not distributed:
        return precompute_targets(
            pool,
            dataset,
            num_classes,
            ipc,
            batch_size,
            kmeans_iterations,
            seed,
            cache_path,
            dataset_name,
            cache_extra=cache_extra,
            cluster_method=cluster_method,
            hdbscan_min_cluster_size=hdbscan_min_cluster_size,
            hdbscan_min_samples=hdbscan_min_samples,
        )

    if rank == 0:
        targets = precompute_targets(
            pool,
            dataset,
            num_classes,
            ipc,
            batch_size,
            kmeans_iterations,
            seed,
            cache_path,
            dataset_name,
            cache_extra=cache_extra,
            cluster_method=cluster_method,
            hdbscan_min_cluster_size=hdbscan_min_cluster_size,
            hdbscan_min_samples=hdbscan_min_samples,
        )
        dist.barrier()
    else:
        dist.barrier()
        targets = precompute_targets(
            pool,
            dataset,
            num_classes,
            ipc,
            batch_size,
            kmeans_iterations,
            seed,
            cache_path,
            dataset_name,
            cache_extra=cache_extra,
            cluster_method=cluster_method,
            hdbscan_min_cluster_size=hdbscan_min_cluster_size,
            hdbscan_min_samples=hdbscan_min_samples,
        )
    dist.barrier()
    return targets


def _real_checkpoint_dir(path: str) -> str:
    return os.path.realpath(os.path.abspath(path))


def _initialization_uses_pool_checkpoint_dir(cfg: dict) -> bool:
    initialization = cfg["initialization"]
    init_dir = initialization.get("ckpt_dir") or cfg["pool"]["ckpt_dir"]
    return _real_checkpoint_dir(init_dir) == _real_checkpoint_dir(cfg["pool"]["ckpt_dir"])


def _initialization_target_in_pool_config(cfg: dict) -> bool:
    initialization = cfg["initialization"]
    return (
        _initialization_uses_pool_checkpoint_dir(cfg)
        and initialization["target_arch"] in cfg["pool"]["archs"]
        and int(initialization["target_checkpoint_epoch"]) in {
            int(epoch) for epoch in cfg["pool"]["checkpoint_epochs"]
        }
    )


def _target_view_in_pool(cfg: dict, pool) -> bool:
    initialization = cfg["initialization"]
    if not _initialization_uses_pool_checkpoint_dir(cfg):
        return False
    try:
        pool.find_view(
            initialization["target_arch"],
            initialization["target_checkpoint_epoch"],
        )
    except ValueError:
        return False
    return True


def _initialization_cache_path(cfg: dict) -> str:
    initialization = cfg["initialization"]
    template = initialization.get("cache_path")
    values = {
        "dataset": cfg["dataset"],
        "ipc": int(cfg["ipc"]),
        "base_ipc": int(cfg["ipc"]),
        "effective_ipc": capm_effective_ipc(cfg),
        "seed": int(cfg["seed"]),
        "target_arch": initialization["target_arch"],
        "target_checkpoint_epoch": int(initialization["target_checkpoint_epoch"]),
    }
    if template:
        return template.format(**values)
    return os.path.join(
        cfg["paths"]["checkpoint_dir"],
        "cache",
        (
            "{dataset}_init_{target_arch}_epoch"
            "{target_checkpoint_epoch}_ipc{ipc}.pt"
        ).format(**values),
    )


def _target_checkpoint_dir(cfg: dict) -> str:
    initialization = cfg["initialization"]
    return os.path.join(
        initialization.get("ckpt_dir") or cfg["pool"]["ckpt_dir"],
        cfg["dataset"],
    )


def _target_checkpoint_path(cfg: dict) -> str:
    initialization = cfg["initialization"]
    return os.path.join(
        _target_checkpoint_dir(cfg),
        f"{initialization['target_arch']}_epoch"
        f"{int(initialization['target_checkpoint_epoch'])}.pt",
    )


def _target_snapshot_epochs(cfg: dict) -> dict[int, int]:
    initialization = cfg["initialization"]
    target_epoch = int(initialization["target_checkpoint_epoch"])
    configured = initialization.get("checkpoint_epochs", cfg["pool"]["checkpoint_epochs"])
    epochs = {int(epoch) for epoch in configured if int(epoch) <= target_epoch}
    epochs.add(target_epoch)
    return {epoch: epoch for epoch in sorted(epochs)}


def ensure_initialization_checkpoint(
    *,
    cfg: dict,
    train_set,
    test_set,
    channel: int,
    num_classes: int,
    im_size,
    device: torch.device,
    distributed: bool,
    rank: int,
):
    """Make the target-architecture checkpoint available before CAPM initializes."""
    initialization = cfg["initialization"]
    target_arch = initialization["target_arch"]
    target_epoch = int(initialization["target_checkpoint_epoch"])
    if _initialization_target_in_pool_config(cfg):
        if rank == 0:
            print(
                "[capm] initialize from matching pool checkpoint: "
                f"{target_arch}_epoch{target_epoch}"
            )
        return

    target_path = _target_checkpoint_path(cfg)
    if rank == 0 and not os.path.exists(target_path):
        tcfg = cfg["embedder_train"]
        snapshot_epochs = _target_snapshot_epochs(cfg)
        train_epochs = max(snapshot_epochs)
        ckpt_dir = _target_checkpoint_dir(cfg)
        os.makedirs(ckpt_dir, exist_ok=True)
        print(
            "[capm] target initialization checkpoint missing; training first: "
            f"{target_arch}_epoch{target_epoch} -> {target_path}"
        )
        print(
            "[capm] target checkpoint source="
            f"{initialization.get('ckpt_dir') or cfg['pool']['ckpt_dir']}, "
            f"snapshots={sorted(snapshot_epochs)}"
        )
        net = get_net(target_arch, channel, num_classes, im_size)
        train_net(
            net,
            train_set,
            test_set,
            epochs=train_epochs,
            batch_size=int(tcfg["batch_size"]),
            lr=float(tcfg["lr"]),
            momentum=float(tcfg["momentum"]),
            weight_decay=float(tcfg["weight_decay"]),
            nesterov=bool(tcfg["nesterov"]),
            min_lr=float(tcfg["min_lr"]),
            device=str(device),
            print_freq=int(tcfg.get("print_freq", 100)),
            snapshot_epochs=snapshot_epochs,
            snapshot_dir=ckpt_dir,
            snapshot_meta={
                "arch": target_arch,
                "role": "target_initialization",
            },
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if distributed:
        dist.barrier()
    if not os.path.exists(target_path):
        raise FileNotFoundError(f"target initialization checkpoint was not created: {target_path}")
    if rank == 0:
        print(f"[capm] target initialization checkpoint ready: {target_path}")


def initialization_medoids(
    *,
    cfg: dict,
    pool,
    dataset,
    channel: int,
    num_classes: int,
    im_size,
    device: torch.device,
    distributed: bool,
    rank: int,
    cache_extra: dict | None = None,
):
    if _target_view_in_pool(cfg, pool):
        return None

    initialization = cfg["initialization"]
    target_arch = initialization["target_arch"]
    target_epoch = int(initialization["target_checkpoint_epoch"])
    ckpt_dir = initialization.get("ckpt_dir") or cfg["pool"]["ckpt_dir"]
    if rank == 0:
        print(
            "[capm] initialization target uses separate checkpoint source: "
            f"{target_arch}_epoch{target_epoch} from {ckpt_dir}"
        )

    init_pool = EmbedderPool(
        archs=[target_arch],
        checkpoint_epochs=[target_epoch],
        checkpoint_dir=ckpt_dir,
        dataset_name=cfg["dataset"],
        channel=channel,
        num_classes=num_classes,
        im_size=im_size,
        device=str(device),
    )
    init_targets = precompute_targets_rank0_first(
        distributed=distributed,
        rank=rank,
        pool=init_pool,
        dataset=dataset,
        num_classes=num_classes,
        # Initialization medoids seed the learnable base images, not the
        # factor-expanded evaluation set.
        ipc=int(cfg["ipc"]),
        batch_size=int(cfg["precompute"]["batch_size"]),
        kmeans_iterations=int(cfg["precompute"]["kmeans_iterations"]),
        seed=int(cfg["seed"]),
        cache_path=_initialization_cache_path(cfg),
        dataset_name=cfg["dataset"],
        cache_extra=cache_extra,
        cluster_method=str(cfg["precompute"].get("cluster_method", "kmeans")),
        hdbscan_min_cluster_size=int(cfg["precompute"].get("hdbscan_min_cluster_size", 25)),
        hdbscan_min_samples=int(cfg["precompute"].get("hdbscan_min_samples", 5)),
    )
    medoids = init_targets["views"][(0, 0)]["medoid_indices"]
    if torch.is_tensor(medoids):
        medoids = medoids.clone()
    else:
        # hdbscan_natural: variable-length per-class medoid lists.
        medoids = [class_medoids.clone() for class_medoids in medoids]
    del init_targets
    del init_pool
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return medoids


def _format_cache_path(template: str, cfg: dict, extra: dict | None = None) -> str:
    values = {
        "dataset": cfg["dataset"],
        "ipc": capm_effective_ipc(cfg),
        "base_ipc": int(cfg["ipc"]),
        "effective_ipc": capm_effective_ipc(cfg),
        "seed": int(cfg["seed"]),
    }
    if extra:
        values.update(extra)
    return template.format(**values)


@contextmanager
def _file_lock(path: str):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    lock_path = path + ".lock"
    with open(lock_path, "w", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _init_strategy(cfg: dict) -> str:
    return str(cfg.get("init", "medoid" if "initialization" in cfg else "real"))


def prepare_pool_and_targets(
    cfg: dict,
    dst_train,
    dst_test,
    *,
    channel: int,
    num_classes: int,
    im_size: Tuple[int, int],
    device: torch.device,
    distributed: bool,
    rank: int,
) -> Tuple[EmbedderPool, Dict, Any]:
    """CAPM 蒸馏前的共享编排，返回 (pool, targets, init_medoid_indices)。

    run_capm.py（DDP）与注册适配器 CAPM（单进程）走同一条路径，保证两个入口
    的 pool / targets / 初始化语义完全一致。
    """
    # normalization 缺省（None）与键缺失等价，统一记为 "default" 以稳定缓存签名。
    cache_extra = {"normalization": cfg.get("normalization") or "default"}
    if _init_strategy(cfg) in ("medoid", "cluster"):
        with nvtx_range("capm.ensure_init_checkpoint"):
            ensure_initialization_checkpoint(
                cfg=cfg,
                train_set=dst_train,
                test_set=dst_test,
                channel=channel,
                num_classes=num_classes,
                im_size=im_size,
                device=device,
                distributed=distributed,
                rank=rank,
            )

    with nvtx_range("capm.build_embedder_pool"):
        pool = build_embedder_pool(cfg, channel, num_classes, im_size, str(device))

    precompute_cfg = cfg["precompute"]
    target_cache_path = _format_cache_path(
        precompute_cfg["cache_path"],
        cfg,
    )

    # Targets are tied to the frozen pool and reused only when its cache key
    # matches. Parallel CAPM jobs can share a seed, so guard cache creation.
    # DDP 下只能由 rank0 持锁计算：若所有 rank 都抢文件锁，rank!=0 会堵在
    # flock 上到不了 precompute_targets_rank0_first 内部的 barrier，与持有
    # 锁、等在 barrier 上的 rank0 互相死锁。
    if distributed and rank != 0:
        with nvtx_range("capm.precompute_targets"):
            targets = precompute_targets_rank0_first(
                distributed=distributed,
                rank=rank,
                pool=pool,
                dataset=dst_train,
                num_classes=num_classes,
                ipc=int(cfg["ipc"]),
                batch_size=int(precompute_cfg["batch_size"]),
                kmeans_iterations=int(precompute_cfg["kmeans_iterations"]),
                seed=int(cfg["seed"]),
                cache_path=target_cache_path,
                dataset_name=cfg["dataset"],
                cache_extra=cache_extra,
                cluster_method=str(precompute_cfg.get("cluster_method", "kmeans")),
                hdbscan_min_cluster_size=int(precompute_cfg.get("hdbscan_min_cluster_size", 25)),
                hdbscan_min_samples=int(precompute_cfg.get("hdbscan_min_samples", 5)),
            )
    else:
        with _file_lock(target_cache_path):
            with nvtx_range("capm.precompute_targets"):
                targets = precompute_targets_rank0_first(
                    distributed=distributed,
                    rank=rank,
                    pool=pool,
                    dataset=dst_train,
                    num_classes=num_classes,
                    ipc=int(cfg["ipc"]),
                    batch_size=int(precompute_cfg["batch_size"]),
                    kmeans_iterations=int(precompute_cfg["kmeans_iterations"]),
                    seed=int(cfg["seed"]),
                    cache_path=target_cache_path,
                    dataset_name=cfg["dataset"],
                    cache_extra=cache_extra,
                    cluster_method=str(precompute_cfg.get("cluster_method", "kmeans")),
                    hdbscan_min_cluster_size=int(precompute_cfg.get("hdbscan_min_cluster_size", 25)),
                    hdbscan_min_samples=int(precompute_cfg.get("hdbscan_min_samples", 5)),
                )
    init_medoid_indices = None
    if _init_strategy(cfg) in ("medoid", "cluster"):
        with nvtx_range("capm.initialization_medoids"):
            init_medoid_indices = initialization_medoids(
                cfg=cfg,
                pool=pool,
                dataset=dst_train,
                channel=channel,
                num_classes=num_classes,
                im_size=im_size,
                device=device,
                distributed=distributed,
                rank=rank,
                cache_extra=cache_extra,
            )
    return pool, targets, init_medoid_indices


@register_method("capm", "distiller")
class CAPM(BaseDistiller):
    """统一 registry 的单进程 CAPM 入口；DDP / 生产长跑仍走 scripts/run_capm.py。

    cfg 为合并校验后的配置（见 config/methods/capm.yaml）；dataset_info 由
    入口脚本运行时注入。history.json / syn_final.pt 等引擎产物写入产物目录，
    标准产物 artifact.pt / meta.json 由基类 run() 补齐。
    """

    def distill(self) -> Dict[str, Any]:
        cfg = self.cfg
        info = cfg["dataset_info"]
        pool, targets, medoids = prepare_pool_and_targets(
            cfg,
            self.dst_train,
            self.dst_test,
            channel=info["channel"],
            num_classes=info["num_classes"],
            im_size=tuple(info["im_size"]),
            device=torch.device(self.device),
            distributed=False,
            rank=0,
        )
        engine = CAPMDistiller(
            cfg,
            pool,
            targets,
            self.dst_train,
            info["channel"],
            info["num_classes"],
            tuple(info["im_size"]),
            self.device,
            amp=False,
            distributed=False,
            rank=0,
            world_size=1,
            initialization_medoid_indices=medoids,
            image_mean=info.get("mean"),
            image_std=info.get("std"),
        )
        _, history = engine.run(str(self.out_dir))
        images, labels = engine.expanded_artifact()
        result: Dict[str, Any] = {"images": images, "labels": labels}
        if history:
            result["info"] = {"final_loss": history[-1]["loss"]}
        return result
