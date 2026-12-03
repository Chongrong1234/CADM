"""Official-style DM plus Qwen3-VL test-centroid matching.

This is deliberately a separate registry method.  The historical DM and
ConvNet teacher Oracle implementations remain untouched so the transductive
control experiment has an auditable code boundary.
"""

from __future__ import annotations

import json
import hashlib
import os
from contextlib import contextmanager
from pathlib import Path

import torch
from torch import nn

from dataset import extract_all_images
from model.qwen_vl_embedder import QwenVLEmbedder
from registry import register_method
from utils.profiling import nvtx_range
from utils.qwen_oracle_gates import qwen_oracle_gate_signature

from .common import (
    clamp_to_valid_range,
    init_syn_from_real,
    real_batch_per_class,
)
from .distribution_matching import DM
from .qwen_experiment_utils import (
    compose_same_class_mosaics,
    cycle_ranked_indices,
    images_from_class_major_indices,
)


def _centroid(embeddings: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.normalize(embeddings.mean(dim=0), p=2, dim=0)


def _dataset_fingerprint(images: torch.Tensor, labels: torch.Tensor) -> str:
    """Hash the exact normalized tensors used to build a Qwen cache."""
    digest = hashlib.sha256()
    for value in (images.detach().cpu().contiguous(), labels.detach().cpu().contiguous()):
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(repr(tuple(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes(order="C"))
    return digest.hexdigest()


def _weighted_gradient_ratio(
    dm_gradient_norm: float,
    qwen_gradient_norm: float,
    oracle_lambda: float,
) -> float | None:
    """Return |lambda|*||g_qwen||/||g_dm||, or None for a zero DM gradient."""
    if dm_gradient_norm <= 0.0:
        return None
    return abs(oracle_lambda) * qwen_gradient_norm / dm_gradient_norm


@contextmanager
def _cache_lock(cache_path: Path):
    """Serialize expensive centroid-cache construction on Linux/Windows."""
    lock_path = cache_path.with_suffix(cache_path.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_RDWR | os.O_CREAT
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    lock_fd = os.open(lock_path, flags, 0o666)
    with os.fdopen(lock_fd, "r+b", buffering=0) as lock_file:
        try:
            import fcntl
        except ImportError:  # pragma: no cover - Windows test environments
            fcntl = None
        if fcntl is not None:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        else:  # pragma: no cover - Windows test environments
            import msvcrt

            if os.fstat(lock_file.fileno()).st_size == 0:
                lock_file.write(b"0")
            lock_file.seek(0)
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_LOCK, 1)
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
            else:  # pragma: no cover - Windows test environments
                import msvcrt

                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)


@register_method("dm_qwen_vl_oracle_centroid", "distiller")
class DMQwenVLOracleCentroid(DM):
    """Official-style DM plus a frozen Qwen test-centroid Oracle term.

    The DM branch is inherited from :class:`DM`, including official Siamese
    DiffAugment and class-summed feature-mean matching.  The Qwen branch sees
    the unaugmented synthetic images and is therefore the only extra variable
    relative to the DM baseline.
    """

    def __init__(self, args, dst_train, dst_test, device, dist_ctx=None):
        super().__init__(args, dst_train, dst_test, device, dist_ctx=dist_ctx)
        info = self.cfg["dataset_info"]
        self._validate_dm_recipe()

        qcfg = self.cfg["qwen_oracle"]
        self.oracle_lambda = float(qcfg["lambda"])
        if self.oracle_lambda < 0:
            raise ValueError("qwen_oracle.lambda must be non-negative")
        self.oracle_reduction = str(qcfg["loss_reduction"])
        if self.oracle_reduction != "mean":
            raise ValueError("this controlled experiment requires Oracle loss_reduction='mean'")
        self.input_layout = str(qcfg.get("input_layout", "single"))
        if self.input_layout not in {"single", "same_class_mosaic"}:
            raise ValueError(
                "qwen_oracle.input_layout must be 'single' or 'same_class_mosaic'"
            )
        self.mosaic_factor = int(qcfg.get("mosaic_factor", 1))
        if self.mosaic_factor < 1:
            raise ValueError("qwen_oracle.mosaic_factor must be positive")
        if self.input_layout == "single" and self.mosaic_factor != 1:
            raise ValueError("single-image Qwen input requires mosaic_factor=1")
        tiles_per_mosaic = self.mosaic_factor ** 2
        if self.input_layout == "same_class_mosaic" and self.ipc % tiles_per_mosaic:
            raise ValueError(
                "same_class_mosaic requires ipc to be divisible by mosaic_factor**2"
            )
        self.qwen_images_per_class = (
            self.ipc
            if self.input_layout == "single"
            else self.ipc // tiles_per_mosaic
        )
        self.syn_batch_size = int(qcfg["syn_batch_size"])
        if self.syn_batch_size != self.qwen_images_per_class:
            raise ValueError(
                "qwen_oracle.syn_batch_size must equal the number of Qwen inputs "
                f"per class ({self.qwen_images_per_class})"
            )
        self.input_mean = tuple(float(v) for v in info["mean"])
        self.input_std = tuple(float(v) for v in info["std"])
        self.test_dataset_fingerprint = _dataset_fingerprint(
            extract_all_images(self.dst_test),
            torch.as_tensor(self.dst_test.targets, dtype=torch.long),
        )

        cpu_rng = torch.get_rng_state()
        cuda_rng = (
            torch.cuda.get_rng_state_all()
            if torch.device(self.device).type == "cuda"
            else None
        )
        self.embedder = QwenVLEmbedder(
            model_id=str(qcfg["model_id"]),
            revision=str(qcfg["revision"]),
            model_path=str(qcfg["model_path"]),
            device=device,
            instruction=str(qcfg["instruction"]),
            output_dim=int(qcfg["output_dim"]),
            max_length=int(qcfg["max_length"]),
            image_min_pixels=int(qcfg["image_min_pixels"]),
            image_max_pixels=int(qcfg["image_max_pixels"]),
            input_mean=self.input_mean,
            input_std=self.input_std,
        )
        self.test_centroids = self._load_or_build_test_centroids(
            Path(str(qcfg["test_centroid_cache"]))
        )
        self.initialization_rankings = None
        if str(self.cfg.get("init", "real")) == "qwen_herding":
            init_cfg = self.cfg["initialization"]
            self.initialization_rankings = self._load_or_build_initialization_rankings(
                Path(str(init_cfg["ranked_indices_cache"]))
            )
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)

        self.diagnostics_interval = int(self.dcfg.get("diagnostics_interval", 100))
        if self.diagnostics_interval < 1:
            raise ValueError("distill.diagnostics_interval must be positive")

    def _validate_dm_recipe(self) -> None:
        """Lock the augmented control to the released official DM recipe."""
        if self.loss_reduction != "sum":
            raise ValueError("this controlled experiment requires DM loss_reduction='sum'")
        if not self.use_dsa or self.diffaug_impl != "official":
            raise ValueError(
                "Qwen Oracle control requires the same official Siamese DiffAugment as DM"
            )

    def _qwen_inputs(self, class_images: torch.Tensor) -> torch.Tensor:
        """Return the configured Qwen inputs for one class.

        The mosaic path only rearranges complete source images.  It never
        resizes or crops them, so four CIFAR 32x32 tensors become one 64x64
        tensor with an exact, differentiable quadrant mapping.
        """
        if self.input_layout == "single":
            return class_images
        return compose_same_class_mosaics(
            class_images,
            factor=self.mosaic_factor,
        )

    def _target_qwen_counts(self, labels: torch.Tensor) -> tuple[list[int], list[int]]:
        source_counts = torch.bincount(labels, minlength=self.num_classes).tolist()
        if self.input_layout == "single":
            return source_counts, source_counts
        tiles = self.mosaic_factor ** 2
        if any(int(count) % tiles for count in source_counts):
            raise RuntimeError(
                "test class counts must be divisible by mosaic_factor**2 for "
                "same_class_mosaic targets"
            )
        return source_counts, [int(count) // tiles for count in source_counts]

    def _load_or_build_test_centroids(self, cache_path: Path) -> torch.Tensor:
        if cache_path.exists():
            payload = torch.load(cache_path, map_location="cpu", weights_only=False)
            centroids = payload.get("centroids") if isinstance(payload, dict) else None
            if centroids is None:
                raise RuntimeError(f"invalid Qwen centroid cache: {cache_path}")
            self._validate_cache_metadata(payload)
            centroids = torch.as_tensor(centroids, dtype=torch.float32)
            expected = (self.num_classes, int(self.cfg["qwen_oracle"]["output_dim"]))
            if tuple(centroids.shape) != expected:
                raise RuntimeError(
                    f"Qwen centroid cache shape {tuple(centroids.shape)} != {expected}"
                )
            if not torch.isfinite(centroids).all():
                raise RuntimeError(f"Qwen centroid cache contains non-finite values: {cache_path}")
            self._validate_centroid_rows(centroids, cache_path)
            return centroids.to(self.device)

        if bool(self.cfg["qwen_oracle"].get("require_precomputed_cache", True)):
            raise FileNotFoundError(
                "Qwen test-centroid cache is required for formal runs; build it first with "
                f"scripts/precompute_qwen_test_centroids.py: {cache_path}"
            )

        with _cache_lock(cache_path):
            # Another process may have completed the cache while we waited.
            if cache_path.exists():
                payload = torch.load(cache_path, map_location="cpu", weights_only=False)
                self._validate_cache_metadata(payload)
                centroids = torch.as_tensor(payload["centroids"], dtype=torch.float32)
                expected = (self.num_classes, int(self.cfg["qwen_oracle"]["output_dim"]))
                if tuple(centroids.shape) != expected:
                    raise RuntimeError(
                        f"Qwen centroid cache shape {tuple(centroids.shape)} != {expected}"
                    )
                self._validate_centroid_rows(centroids, cache_path)
                return centroids.to(self.device)

            images = extract_all_images(self.dst_test)
            labels = torch.as_tensor(self.dst_test.targets, dtype=torch.long)
            sums = torch.zeros(
                self.num_classes,
                int(self.cfg["qwen_oracle"]["output_dim"]),
                dtype=torch.float64,
            )
            counts = torch.zeros(self.num_classes, dtype=torch.long)
            batch_size = int(self.cfg["qwen_oracle"]["test_batch_size"])
            with torch.no_grad(), nvtx_range("dm_qwen_vl_oracle.precompute_test_centroids"):
                for class_idx in range(self.num_classes):
                    class_images = images[labels == class_idx]
                    qwen_images = self._qwen_inputs(class_images)
                    for start in range(0, len(qwen_images), batch_size):
                        emb = self.embedder.reference_embeddings(
                            qwen_images[start:start + batch_size]
                        )
                        sums[class_idx] += emb.to(torch.float64).sum(dim=0).cpu()
                        counts[class_idx] += int(emb.shape[0])
            if (counts == 0).any():
                raise RuntimeError("Qwen test centroid precompute found an empty class")
            centroids = torch.nn.functional.normalize(
                sums / counts[:, None], p=2, dim=1
            ).to(torch.float32)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
            torch.save(
                {
                    "centroids": centroids,
                    "model_id": self.cfg["qwen_oracle"]["model_id"],
                    "revision": self.cfg["qwen_oracle"]["revision"],
                    "output_dim": int(self.cfg["qwen_oracle"]["output_dim"]),
                    "centroid_algorithm_version": self.cfg["qwen_oracle"][
                        "centroid_algorithm_version"
                    ],
                    "normalization": self.cfg.get("normalization", "default"),
                    "cache_schema_version": 4,
                    "dataset": self.cfg["dataset"],
                    "split": "test",
                    "dataset_size": len(self.dst_test),
                    "source_class_counts": torch.bincount(
                        labels, minlength=self.num_classes
                    ).tolist(),
                    "class_counts": counts.tolist(),
                    "dataset_fingerprint": self.test_dataset_fingerprint,
                    "instruction": self.cfg["qwen_oracle"]["instruction"],
                    "input_mean": list(self.input_mean),
                    "input_std": list(self.input_std),
                    "input_layout": self.input_layout,
                    "mosaic_factor": self.mosaic_factor,
                    "embedder_provenance": self.embedder.provenance(),
                },
                tmp_path,
            )
            tmp_path.replace(cache_path)
        return centroids.to(self.device)

    @staticmethod
    def _validate_centroid_rows(centroids: torch.Tensor, cache_path: Path) -> None:
        if not torch.isfinite(centroids).all():
            raise RuntimeError(f"Qwen centroid cache contains non-finite values: {cache_path}")
        norms = centroids.norm(p=2, dim=1)
        if not torch.allclose(norms, torch.ones_like(norms), atol=5e-5, rtol=0.0):
            raise RuntimeError(f"Qwen centroid cache rows are not L2-normalized: {cache_path}")

    def _validate_cache_metadata(self, payload: dict) -> None:
        qcfg = self.cfg["qwen_oracle"]
        targets = torch.as_tensor(self.dst_test.targets, dtype=torch.long)
        source_counts, qwen_counts = self._target_qwen_counts(targets)
        expected = {
            "model_id": qcfg["model_id"],
            "revision": qcfg["revision"],
            "output_dim": int(qcfg["output_dim"]),
            "centroid_algorithm_version": qcfg["centroid_algorithm_version"],
            "normalization": self.cfg.get("normalization", "default"),
            "cache_schema_version": 4,
            "dataset": self.cfg["dataset"],
            "split": "test",
            "dataset_size": len(self.dst_test),
            "source_class_counts": source_counts,
            "class_counts": qwen_counts,
            "dataset_fingerprint": self.test_dataset_fingerprint,
            "instruction": qcfg["instruction"],
            "input_mean": list(self.input_mean),
            "input_std": list(self.input_std),
            "input_layout": self.input_layout,
            "mosaic_factor": self.mosaic_factor,
            "embedder_provenance": self.embedder.provenance(),
        }
        for key, value in expected.items():
            if payload.get(key) != value:
                raise RuntimeError(
                    f"Qwen centroid cache metadata mismatch for {key}: "
                    f"expected {value!r}, got {payload.get(key)!r}"
                )

    def _initialization_metadata(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
    ) -> dict:
        init_cfg = self.cfg["initialization"]
        return {
            "cache_schema_version": 2,
            "strategy": "qwen_herding",
            "center_source": "test_centroid",
            "centroid_algorithm_version": self.cfg["qwen_oracle"][
                "centroid_algorithm_version"
            ],
            "target_input_layout": self.input_layout,
            "target_mosaic_factor": self.mosaic_factor,
            "target_centroids_sha256": _dataset_fingerprint(
                self.test_centroids,
                torch.arange(self.num_classes, dtype=torch.long),
            ),
            "test_dataset_fingerprint": self.test_dataset_fingerprint,
            "dataset": self.cfg["dataset"],
            "split": "train",
            "dataset_size": len(self.dst_train),
            "class_counts": torch.bincount(
                labels, minlength=self.num_classes
            ).tolist(),
            "dataset_fingerprint": _dataset_fingerprint(images, labels),
            "model_id": self.cfg["qwen_oracle"]["model_id"],
            "revision": self.cfg["qwen_oracle"]["revision"],
            "output_dim": int(self.cfg["qwen_oracle"]["output_dim"]),
            "instruction": self.cfg["qwen_oracle"]["instruction"],
            "distance": str(init_cfg["distance"]),
            "input_mean": list(self.input_mean),
            "input_std": list(self.input_std),
            "embedder_provenance": self.embedder.provenance(),
        }

    def _validate_initialization_cache(
        self,
        payload: dict,
        images: torch.Tensor,
        labels: torch.Tensor,
        cache_path: Path,
    ) -> list[torch.Tensor]:
        expected = self._initialization_metadata(images, labels)
        for key, value in expected.items():
            if payload.get(key) != value:
                raise RuntimeError(
                    f"Qwen initialization cache metadata mismatch for {key}: "
                    f"expected {value!r}, got {payload.get(key)!r}"
                )
        ranked = payload.get("ranked_indices")
        if not isinstance(ranked, (list, tuple)) or len(ranked) != self.num_classes:
            raise RuntimeError(f"invalid ranked_indices in Qwen cache: {cache_path}")
        normalized = []
        for class_idx, values in enumerate(ranked):
            values = torch.as_tensor(values, dtype=torch.long).flatten()
            expected_count = int(expected["class_counts"][class_idx])
            if values.numel() != expected_count or torch.unique(values).numel() != expected_count:
                raise RuntimeError(
                    f"Qwen initialization ranking for class {class_idx} is not a "
                    f"complete permutation of {expected_count} samples"
                )
            if int(values.min()) < 0 or int(values.max()) >= len(self.dst_train):
                raise RuntimeError(
                    f"Qwen initialization ranking contains an out-of-range index: {cache_path}"
                )
            if not torch.all(labels.index_select(0, values) == class_idx):
                raise RuntimeError(
                    f"Qwen initialization ranking crosses class labels: {cache_path}"
                )
            normalized.append(values.cpu())
        return normalized

    def _load_or_build_initialization_rankings(
        self,
        cache_path: Path,
    ) -> list[torch.Tensor]:
        init_cfg = self.cfg["initialization"]
        if str(init_cfg["distance"]) != "squared_euclidean_on_l2":
            raise ValueError(
                "qwen_herding requires distance='squared_euclidean_on_l2'"
            )
        images = extract_all_images(self.dst_train)
        labels = torch.as_tensor(self.dst_train.targets, dtype=torch.long)

        def load_existing() -> list[torch.Tensor] | None:
            if not cache_path.exists():
                return None
            payload = torch.load(cache_path, map_location="cpu", weights_only=False)
            if not isinstance(payload, dict):
                raise RuntimeError(f"invalid Qwen initialization cache: {cache_path}")
            return self._validate_initialization_cache(
                payload, images, labels, cache_path
            )

        cached = load_existing()
        if cached is not None:
            return cached
        if bool(init_cfg.get("require_precomputed_cache", True)):
            raise FileNotFoundError(
                "Qwen herding initialization cache is required for formal runs; "
                "build it first with scripts/precompute_qwen_test_centroids.py: "
                f"{cache_path}"
            )

        with _cache_lock(cache_path):
            cached = load_existing()
            if cached is not None:
                return cached
            ranked_indices = []
            batch_size = int(init_cfg["batch_size"])
            with torch.no_grad(), nvtx_range("dm_qwen_vl_oracle.precompute_init_ranking"):
                for class_idx in range(self.num_classes):
                    global_indices = torch.nonzero(labels == class_idx).flatten()
                    class_images = images.index_select(0, global_indices)
                    distance_parts = []
                    target = self.test_centroids[class_idx].to(self.device)
                    for start in range(0, len(class_images), batch_size):
                        embeddings = self.embedder.reference_embeddings(
                            class_images[start:start + batch_size]
                        )
                        distance_parts.append(
                            (embeddings - target).square().sum(dim=1).cpu()
                        )
                    distances = torch.cat(distance_parts)
                    order = torch.argsort(distances, stable=True)
                    ranked_indices.append(global_indices.index_select(0, order).cpu())
            payload = self._initialization_metadata(images, labels)
            payload["ranked_indices"] = ranked_indices
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
            torch.save(payload, tmp_path)
            tmp_path.replace(cache_path)
            return ranked_indices

    def _initialize_synthetic_images(self) -> tuple[torch.Tensor, torch.Tensor]:
        init_strategy = str(self.cfg.get("init", "real"))
        if init_strategy != "qwen_herding":
            return init_syn_from_real(
                self.dst_train,
                self.num_classes,
                self.ipc,
                self.channel,
                self.im_size,
                generator=self.generator,
                init=init_strategy,
            )
        if self.initialization_rankings is None:
            raise RuntimeError("qwen_herding rankings were not initialized")
        selected = cycle_ranked_indices(
            self.initialization_rankings,
            count_per_class=self.ipc,
            cycle_size=int(self.cfg["initialization"]["cycle_size"]),
        )
        return images_from_class_major_indices(self.dst_train, selected)

    def _qwen_component(self, images: torch.Tensor):
        total_value = images.new_zeros(())
        total_grad = torch.zeros_like(images)
        errors = []
        for c in range(self.num_classes):
            syn = images[c * self.ipc:(c + 1) * self.ipc]
            qwen_inputs = self._qwen_inputs(syn)
            emb = self.embedder(qwen_inputs)
            syn_center = _centroid(emb)
            target = self.test_centroids[c].to(emb.device)
            error = (syn_center - target).square().mean()
            error_value = error.detach()
            total_value = total_value + error_value
            errors.append(error_value)
            # Accumulate one class gradient at a time to avoid retaining ten
            # simultaneous Qwen 8B graphs on the 24GB card.
            class_grad = torch.autograd.grad(error, images, retain_graph=False)[0]
            total_grad.add_(class_grad)
            del class_grad, error, syn_center, emb, qwen_inputs
        # Feature dimensions use MSE (mean); classes follow DM and Algorithm 1
        # of the paper, i.e. their losses and gradients are summed.
        return total_value, total_grad, errors

    def _qwen_component_or_zero(self, images: torch.Tensor):
        """Avoid touching Qwen in the lambda=0 DM-alignment control.

        Model/cache construction deliberately remains strict in ``__init__``;
        this only ensures the iterative path has exactly the pure-DM gradient
        and does not add numerical work or a possible RNG side effect.
        """
        if self.oracle_lambda == 0.0:
            zero = images.new_zeros(())
            return zero, torch.zeros_like(images), [zero for _ in range(self.num_classes)]
        return self._qwen_component(images)

    def distill(self):
        images, labels = self._initialize_synthetic_images()
        images = nn.Parameter(images.to(self.device))
        labels = labels.to(self.device)
        optimizer = torch.optim.SGD(
            [images], lr=float(self.dcfg["image_lr"]),
            momentum=float(self.cfg.get("image_momentum", 0.5)),
        )
        self._shard_generator(self.generator)
        history = []
        diagnostics = []
        writer = None
        if self._is_main:
            # TensorBoard is part of the controlled experiment record.  Keep
            # the writer on the experiment log directory so the scalar trace
            # travels with the run and does not depend on the result layout.
            from torch.utils.tensorboard import SummaryWriter

            tensorboard_dir = self.out_dir / "tensorboard"
            tensorboard_dir.mkdir(parents=True, exist_ok=True)
            writer = SummaryWriter(log_dir=str(tensorboard_dir))
        for iteration in range(1, int(self.dcfg["iterations"]) + 1):
            net = self._new_network()
            real_by_class = real_batch_per_class(
                self.dst_train, self.num_classes, int(self.dcfg["batch_real_per_class"]),
                generator=self.generator, device=self.device, replacement=False,
            )
            optimizer.zero_grad(set_to_none=True)
            self._np_aug_syn = []
            # The two component gradients are independent.  Compute the
            # memory-heavy Qwen graph first, release it, and only then build
            # the DM graph.  Summing the two exact image gradients below is
            # algebraically identical to differentiating their weighted loss.
            with nvtx_range("dm_qwen_vl_oracle.qwen_loss"):
                qwen_value, qwen_grad, class_errors = self._qwen_component_or_zero(images)

            with nvtx_range("dm_qwen_vl_oracle.dm_loss"):
                dm_loss = self._distribution_loss(net, images, labels, real_by_class)
                dm_grad = torch.autograd.grad(dm_loss, images, retain_graph=False)[0]
                dm_value = dm_loss.detach()
            del dm_loss, net, real_by_class

            loss_value = dm_value + self.oracle_lambda * qwen_value
            if not bool(torch.isfinite(loss_value).item()):
                raise FloatingPointError(f"non-finite Qwen Oracle loss at iteration {iteration}")

            diagnostic_step = iteration == 1 or iteration % self.diagnostics_interval == 0
            if diagnostic_step:
                dm_norm = torch.linalg.vector_norm(dm_grad)
                qwen_norm = torch.linalg.vector_norm(qwen_grad)
                denom = dm_norm * qwen_norm
                cosine = (dm_grad * qwen_grad).sum() / denom if denom > 0 else denom
                dm_norm_value = float(dm_norm.detach().cpu())
                qwen_norm_value = float(qwen_norm.detach().cpu())
                weighted_qwen_norm_value = abs(self.oracle_lambda) * qwen_norm_value
                diagnostics.append({
                    "iter": iteration,
                    "dm_grad_norm": dm_norm_value,
                    "qwen_grad_norm": qwen_norm_value,
                    "weighted_qwen_grad_norm": weighted_qwen_norm_value,
                    "weighted_qwen_to_dm_grad_ratio": _weighted_gradient_ratio(
                        dm_norm_value, qwen_norm_value, self.oracle_lambda
                    ),
                    "grad_cosine": float(cosine.detach().cpu()),
                    "centroid_class_errors": [float(v.cpu()) for v in class_errors],
                    "centroid_class_cosines": [
                        max(
                            -1.0,
                            min(
                                1.0,
                                float(
                                    1.0
                                    - 0.5
                                    * int(self.cfg["qwen_oracle"]["output_dim"])
                                    * v.cpu()
                                ),
                            ),
                        )
                        for v in class_errors
                    ],
                })
            with nvtx_range("dm_qwen_vl_oracle.backward"):
                images.grad = dm_grad + self.oracle_lambda * qwen_grad
            self._opt_step(optimizer)
            with torch.no_grad():
                images.copy_(clamp_to_valid_range(images, self.image_min, self.image_max))
            history.append({
                "iter": iteration,
                "loss": float(loss_value.cpu()),
                "l_dm": float(dm_value.cpu()),
                "l_qwen_oracle": float(qwen_value.cpu()),
            })
            if writer is not None:
                writer.add_scalar("loss/total", history[-1]["loss"], iteration)
                writer.add_scalar("loss/dm", history[-1]["l_dm"], iteration)
                writer.add_scalar("loss/qwen_oracle", history[-1]["l_qwen_oracle"], iteration)
                if diagnostic_step:
                    record = diagnostics[-1]
                    writer.add_scalar("gradient/dm_norm", record["dm_grad_norm"], iteration)
                    writer.add_scalar("gradient/qwen_norm", record["qwen_grad_norm"], iteration)
                    writer.add_scalar(
                        "gradient/weighted_qwen_norm",
                        record["weighted_qwen_grad_norm"],
                        iteration,
                    )
                    if record["weighted_qwen_to_dm_grad_ratio"] is not None:
                        writer.add_scalar(
                            "gradient/weighted_qwen_to_dm_ratio",
                            record["weighted_qwen_to_dm_grad_ratio"],
                            iteration,
                        )
                    writer.add_scalar("gradient/cosine", record["grad_cosine"], iteration)
                    for class_idx, error_value in enumerate(record["centroid_class_errors"]):
                        writer.add_scalar(
                            f"centroid_error/class_{class_idx}", error_value, iteration
                        )
                    for class_idx, cosine_value in enumerate(
                        record["centroid_class_cosines"]
                    ):
                        writer.add_scalar(
                            f"centroid_cosine/class_{class_idx}", cosine_value, iteration
                        )
            if self._is_main and (iteration == 1 or iteration % int(self.dcfg["log_interval"]) == 0):
                print(
                    f"[{self.method_name} {iteration}/{self.dcfg['iterations']}] "
                    f"loss={history[-1]['loss']:.6f} "
                    f"l_dm={history[-1]['l_dm']:.6f} "
                    f"l_qwen={history[-1]['l_qwen_oracle']:.6f}"
                )
        if self._is_main:
            if writer is not None:
                writer.flush()
                writer.close()
            with open(self.out_dir / "history.json", "w", encoding="utf-8") as file:
                json.dump(history, file, ensure_ascii=False, indent=1)
            with open(self.out_dir / "diagnostics.json", "w", encoding="utf-8") as file:
                json.dump(
                    {
                        "records": diagnostics,
                        "oracle_lambda": self.oracle_lambda,
                        "preflight_config_signature": qwen_oracle_gate_signature(self.cfg),
                        "weighted_qwen_to_dm_formula": "abs(lambda)*norm(g_qwen)/norm(g_dm)",
                        "centroid_cosine_formula": (
                            "1 - 0.5 * embedding_dim * centroid_mse; clipped to [-1,1]"
                        ),
                        "task_specific_loss": "qwen_oracle",
                    },
                    file,
                    indent=1,
                )
        return {
            "images": images.detach().cpu(),
            "labels": labels.detach().cpu(),
            "info": {
                "final_loss": history[-1]["loss"],
                "final_dm_loss": history[-1]["l_dm"],
                "final_qwen_oracle_loss": history[-1]["l_qwen_oracle"],
                "iterations": int(self.dcfg["iterations"]),
                "oracle_model": self.cfg["qwen_oracle"]["model_id"],
                "qwen_input_layout": self.input_layout,
                "qwen_mosaic_factor": self.mosaic_factor,
            },
        }


@register_method("dm_qwen_vl_oracle_centroid_noaug", "distiller")
class DMQwenVLOracleCentroidNoAug(DMQwenVLOracleCentroid):
    """Official DM with every image transform disabled plus the Qwen term."""

    def _validate_dm_recipe(self) -> None:
        if self.loss_reduction != "sum":
            raise ValueError("the no-transform control requires DM loss_reduction='sum'")
        if self.use_dsa:
            raise ValueError("the no-transform control requires dsa=false")
        if bool(self.cfg.get("eval", {}).get("augment_train", False)):
            raise ValueError("the no-transform control requires eval.augment_train=false")
