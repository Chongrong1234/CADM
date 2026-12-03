"""RDED selection baseline and DM initialized from RDED selections.

This implementation follows the official RDED CIFAR synthesis path:

1. sample ``mipc`` real candidates per class without replacement;
2. create ``num_crops`` square RandomResizedCrop views per candidate;
3. retain the crop with the lowest observer cross-entropy for each candidate;
4. rank candidates by that score and retain ``ipc * factor**2`` patches;
5. assemble the retained patches with RDED's position-major tiling.

Official CIFAR-10 RDED uses ``factor=1``.  The Qwen 64x64 experiment uses a
separate full-image 2x2 mosaic path because it preserves four complete 32x32
images rather than cropping them down to 16x16.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as tv_functional

from dataset import extract_all_images
from model.rded_observer import RDEDConvNetObserver, load_rded_observer_checkpoint
from registry import register_method
from utils.profiling import nvtx_range
from utils.rded_io import jpeg_roundtrip

from .base import BaseDistiller
from .distribution_matching import DM


@dataclass
class RDEDSelection:
    images: torch.Tensor
    labels: torch.Tensor
    source_indices: torch.Tensor
    crop_indices: torch.Tensor
    scores: torch.Tensor
    observer_provenance: dict[str, Any]


def _square_random_resized_crop(
    image: torch.Tensor,
    *,
    output_size: int,
    scale: tuple[float, float],
    generator: torch.Generator,
) -> torch.Tensor:
    """Tensor equivalent of RDED's square ``RandomResizedCrop`` draw."""
    if image.ndim != 3:
        raise ValueError("RDED crop input must have shape [C,H,W]")
    if output_size < 1:
        raise ValueError("RDED crop output size must be positive")
    scale_min, scale_max = (float(scale[0]), float(scale[1]))
    if not 0.0 < scale_min <= scale_max:
        raise ValueError("RDED crop scale must satisfy 0 < min <= max")
    height, width = int(image.shape[-2]), int(image.shape[-1])
    area = height * width
    # Match torchvision.transforms.RandomResizedCrop.get_params used by the
    # released RDED MultiRandomCrop.  In particular, ratio=(1, 1) still draws
    # the (constant) log-aspect-ratio sample; keeping that draw preserves the
    # official RNG stream for the following crop coordinates.
    log_ratio = torch.log(torch.tensor([1.0, 1.0], dtype=torch.float32))

    top = left = 0
    crop_height, crop_width = height, width
    for _ in range(10):
        target_area = area * float(
            torch.empty(1, dtype=torch.float32).uniform_(
                scale_min, scale_max, generator=generator
            ).item()
        )
        aspect_ratio = float(
            torch.exp(
                torch.empty(1, dtype=torch.float32).uniform_(
                    float(log_ratio[0]),
                    float(log_ratio[1]),
                    generator=generator,
                )
            ).item()
        )
        crop_width = int(round(math.sqrt(target_area * aspect_ratio)))
        crop_height = int(round(math.sqrt(target_area / aspect_ratio)))
        if 0 < crop_width <= width and 0 < crop_height <= height:
            top = int(
                torch.randint(
                    0,
                    height - crop_height + 1,
                    (),
                    generator=generator,
                )
            )
            left = int(
                torch.randint(
                    0,
                    width - crop_width + 1,
                    (),
                    generator=generator,
                )
            )
            break
    else:
        crop_height = crop_width = min(height, width)
        top = (height - crop_height) // 2
        left = (width - crop_width) // 2

    return tv_functional.resized_crop(
        image,
        top,
        left,
        crop_height,
        crop_width,
        [int(output_size), int(output_size)],
        interpolation=InterpolationMode.BILINEAR,
        antialias=True,
    )


def _center_pad(images: torch.Tensor, height: int, width: int) -> torch.Tensor:
    vertical = int(height) - int(images.shape[-2])
    horizontal = int(width) - int(images.shape[-1])
    if vertical < 0 or horizontal < 0:
        raise ValueError("RDED observer padding target is smaller than the crop")
    return F.pad(
        images,
        (
            horizontal // 2,
            horizontal - horizontal // 2,
            vertical // 2,
            vertical - vertical // 2,
        ),
    )


def _rded_position_major_mix(
    patches: torch.Tensor,
    *,
    ipc: int,
    factor: int,
    output_size: tuple[int, int],
) -> torch.Tensor:
    """Assemble selected patches exactly in official RDED tile order."""
    ipc = int(ipc)
    factor = int(factor)
    if ipc < 1 or factor < 1:
        raise ValueError("RDED ipc and factor must be positive")
    expected = ipc * factor * factor
    if patches.ndim != 4 or patches.shape[0] != expected:
        raise ValueError(
            f"RDED mix expects {expected} patches, got {tuple(patches.shape)}"
        )
    height, width = (int(output_size[0]), int(output_size[1]))
    h_base, h_remainder = divmod(height, factor)
    w_base, w_remainder = divmod(width, factor)
    mixed = patches.new_empty(ipc, patches.shape[1], height, width)
    tile_index = 0
    h_start = 0
    for row in range(factor):
        tile_height = h_base + (1 if row < h_remainder else 0)
        w_start = 0
        for column in range(factor):
            tile_width = w_base + (1 if column < w_remainder else 0)
            block = patches[tile_index * ipc:(tile_index + 1) * ipc]
            if tuple(block.shape[-2:]) != (tile_height, tile_width):
                # The official implementation calls F.interpolate without a
                # mode.  Nearest-neighbor is therefore the exact default for
                # non-divisible output sizes; CIFAR factor 1/2 never uses it.
                block = F.interpolate(block, size=(tile_height, tile_width))
            mixed[
                :,
                :,
                h_start:h_start + tile_height,
                w_start:w_start + tile_width,
            ] = block
            tile_index += 1
            w_start += tile_width
        h_start += tile_height
    return mixed


def _observer_state(cfg: dict, *, num_classes: int, channel: int, im_size, device: str):
    observer_cfg = cfg["observer"]
    architecture = str(observer_cfg["architecture"])
    if architecture != "rded_conv3_bn_official":
        raise ValueError(
            "RDED currently supports only architecture='rded_conv3_bn_official' "
            "so the published CIFAR checkpoint is loaded exactly"
        )
    cpu_state = torch.get_rng_state()
    cuda_state = (
        torch.cuda.get_rng_state_all()
        if torch.device(device).type == "cuda"
        else None
    )
    try:
        observer = RDEDConvNetObserver(
            num_classes=num_classes,
            channel=channel,
            im_size=tuple(im_size),
            depth=3,
            width=128,
        )
        provenance = load_rded_observer_checkpoint(
            observer,
            str(observer_cfg["checkpoint"]),
            state_key=str(observer_cfg["state_key"]),
        )
    finally:
        # Observer construction consumes the process RNG.  Restore it so the
        # subsequent DM random-network stream is comparable to plain DM.
        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)
    observer.requires_grad_(False)
    observer.eval().to(device)
    provenance.update({"architecture": architecture})
    return observer, provenance


def synthesize_rded(
    dataset,
    *,
    cfg: dict,
    dataset_info: dict,
    ipc: int,
    device: str,
    generator: torch.Generator,
) -> RDEDSelection:
    """Run deterministic, optimization-free RDED synthesis for one dataset."""
    num_classes = int(dataset_info["num_classes"])
    channel = int(dataset_info["channel"])
    im_size = tuple(int(value) for value in dataset_info["im_size"])
    if len(im_size) != 2 or im_size[0] != im_size[1]:
        raise ValueError("the current official RDED path requires square inputs")
    factor = int(cfg["factor"])
    if factor < 1 or factor > im_size[0]:
        raise ValueError("RDED factor must be in [1, image_size]")
    candidate_count = int(cfg["candidate_images_per_class"])
    num_crops = int(cfg["num_crops"])
    score_batch_size = int(cfg["score_batch_size"])
    if min(candidate_count, num_crops, score_batch_size) < 1:
        raise ValueError("RDED candidate, crop, and score batch counts must be positive")
    scale = (float(cfg["crop_scale_min"]), float(cfg["crop_scale_max"]))
    patch_size = im_size[0] // factor
    if patch_size < 1:
        raise ValueError("RDED factor leaves an empty patch")

    all_images = extract_all_images(dataset)
    targets = torch.as_tensor(dataset.targets, dtype=torch.long)
    mean = torch.as_tensor(dataset_info["mean"], dtype=all_images.dtype).view(1, -1, 1, 1)
    std = torch.as_tensor(dataset_info["std"], dtype=all_images.dtype).view(1, -1, 1, 1)
    raw_images = (all_images * std + mean).clamp(0.0, 1.0)

    observer, provenance = _observer_state(
        cfg,
        num_classes=num_classes,
        channel=channel,
        im_size=im_size,
        device=device,
    )
    observer_mean = torch.as_tensor(
        cfg["observer"]["input_mean"], dtype=raw_images.dtype
    ).view(1, -1, 1, 1)
    observer_std = torch.as_tensor(
        cfg["observer"]["input_std"], dtype=raw_images.dtype
    ).view(1, -1, 1, 1)
    if torch.any(observer_std <= 0) or observer_mean.shape[1] != channel:
        raise ValueError("invalid RDED observer normalization")

    class_outputs = []
    class_sources = []
    class_crop_choices = []
    class_scores = []
    tiles = factor * factor
    required = int(ipc) * tiles
    with torch.no_grad(), nvtx_range("rded.synthesize"):
        for class_idx in range(num_classes):
            class_indices = torch.nonzero(targets == class_idx).flatten()
            if candidate_count > class_indices.numel():
                raise ValueError(
                    f"RDED candidate_images_per_class={candidate_count} exceeds "
                    f"class {class_idx} size={class_indices.numel()}"
                )
            if required > candidate_count:
                raise ValueError(
                    f"RDED needs ipc*factor**2={required} candidates but only "
                    f"{candidate_count} were requested"
                )
            order = torch.randperm(class_indices.numel(), generator=generator)
            candidate_indices = class_indices.index_select(0, order[:candidate_count])
            candidates = raw_images.index_select(0, candidate_indices)

            crop_rows = []
            with nvtx_range("rded.random_resized_crops"):
                for candidate in candidates:
                    crop_rows.append(
                        torch.stack(
                            [
                                _square_random_resized_crop(
                                    candidate,
                                    output_size=patch_size,
                                    scale=scale,
                                    generator=generator,
                                )
                                for _ in range(num_crops)
                            ]
                        )
                    )
            crops = torch.stack(crop_rows)  # [mipc, num_crops, C, s, s]
            flat = crops.reshape(candidate_count * num_crops, channel, patch_size, patch_size)
            observer_inputs = (flat - observer_mean) / observer_std
            observer_inputs = _center_pad(observer_inputs, *im_size)
            logits = []
            with nvtx_range("rded.observer_score"):
                for start in range(0, observer_inputs.shape[0], score_batch_size):
                    logits.append(
                        observer(observer_inputs[start:start + score_batch_size].to(device))
                        .detach()
                        .cpu()
                    )
            logits = torch.cat(logits, dim=0)
            repeated_labels = torch.full(
                (logits.shape[0],), class_idx, dtype=torch.long
            )
            losses = F.cross_entropy(logits, repeated_labels, reduction="none")
            losses = losses.reshape(candidate_count, num_crops)
            best_scores, best_crop = losses.min(dim=1)
            best_patches = crops[
                torch.arange(candidate_count, dtype=torch.long),
                best_crop,
            ]
            ranked_candidates = torch.argsort(best_scores, stable=True)[:required]
            selected_patches = best_patches.index_select(0, ranked_candidates)
            mixed_raw = _rded_position_major_mix(
                selected_patches,
                ipc=int(ipc),
                factor=factor,
                output_size=im_size,
            )
            # The released synthesizer writes every selected image as JPEG
            # and its retraining code reads those files through ImageFolder.
            # Materialize that boundary once in the canonical artifact so
            # common evaluation and DM+RDED start from identical pixels.  The
            # paper evaluator must not encode this artifact a second time.
            if bool(cfg.get("jpeg_roundtrip", True)):
                mixed_raw = torch.stack(
                    [jpeg_roundtrip(image) for image in mixed_raw]
                )
            class_outputs.append((mixed_raw - mean) / std)
            class_sources.append(candidate_indices.index_select(0, ranked_candidates))
            class_crop_choices.append(best_crop.index_select(0, ranked_candidates))
            class_scores.append(best_scores.index_select(0, ranked_candidates))

    images = torch.cat(class_outputs, dim=0).contiguous()
    labels = torch.arange(num_classes, dtype=torch.long).repeat_interleave(int(ipc))
    if not torch.isfinite(images).all():
        raise FloatingPointError("RDED synthesis produced non-finite images")
    return RDEDSelection(
        images=images,
        labels=labels,
        source_indices=torch.stack(class_sources),
        crop_indices=torch.stack(class_crop_choices),
        scores=torch.stack(class_scores),
        observer_provenance=provenance,
    )


@register_method("rded", "distiller")
class RDED(BaseDistiller):
    """Optimization-free official CIFAR RDED baseline."""

    def __init__(self, args, dst_train, dst_test, device, dist_ctx=None):
        super().__init__(args, dst_train, dst_test, device, dist_ctx=dist_ctx)
        self.ipc = int(self.cfg["ipc"])
        self.generator = torch.Generator().manual_seed(int(self.cfg.get("seed", 0)))

    def distill(self):
        selection = synthesize_rded(
            self.dst_train,
            cfg=self.cfg["rded"],
            dataset_info=self.cfg["dataset_info"],
            ipc=self.ipc,
            device=str(self.device),
            generator=self.generator,
        )
        return {
            "images": selection.images,
            "labels": selection.labels,
            "source_indices": selection.source_indices,
            "crop_indices": selection.crop_indices,
            "observer_scores": selection.scores,
            "info": {
                "observer_checkpoint": selection.observer_provenance["checkpoint"],
                "observer_checkpoint_sha256": selection.observer_provenance[
                    "checkpoint_sha256"
                ],
                "observer_architecture": selection.observer_provenance["architecture"],
                "rded_factor": int(self.cfg["rded"]["factor"]),
                "rded_num_crops": int(self.cfg["rded"]["num_crops"]),
                "rded_candidate_images_per_class": int(
                    self.cfg["rded"]["candidate_images_per_class"]
                ),
            },
        }


@register_method("dm_rded", "distiller")
class DMRDED(DM):
    """Official DM optimization initialized from a strict RDED selection."""

    def _initialize_synthetic_images(self) -> tuple[torch.Tensor, torch.Tensor]:
        selection = synthesize_rded(
            self.dst_train,
            cfg=self.cfg["rded"],
            dataset_info=self.cfg["dataset_info"],
            ipc=self.ipc,
            device=str(self.device),
            generator=self.generator,
        )
        self._rded_selection = selection
        return selection.images, selection.labels

    def distill(self):
        result = super().distill()
        selection = getattr(self, "_rded_selection", None)
        if selection is None:
            raise RuntimeError("DM+RDED initialization did not run")
        result.setdefault("info", {}).update(
            {
                "initialization": "rded",
                "observer_checkpoint": selection.observer_provenance["checkpoint"],
                "observer_checkpoint_sha256": selection.observer_provenance[
                    "checkpoint_sha256"
                ],
                "observer_architecture": selection.observer_provenance["architecture"],
                "rded_factor": int(self.cfg["rded"]["factor"]),
                "rded_num_crops": int(self.cfg["rded"]["num_crops"]),
            }
        )
        return result


__all__ = [
    "DMRDED",
    "RDED",
    "RDEDSelection",
    "_rded_position_major_mix",
    "_square_random_resized_crop",
    "synthesize_rded",
]
