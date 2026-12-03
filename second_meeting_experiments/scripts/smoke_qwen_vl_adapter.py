"""Remote gate for official-vs-differentiable Qwen image preprocessing.

This script does not distill or write an experiment artifact.  It verifies the
one approximation the formal Oracle method must make: replacing the released
PIL preprocessing path with a differentiable tensor path for synthetic images.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F

from dataset import extract_all_images, load_dataset
from method.qwen_experiment_utils import compose_same_class_mosaics
from model.qwen_vl_embedder import QwenVLEmbedder
from utils.config import load_method_config
from utils.profiling import nvtx_range, print_profiling_banner, profile_run
from utils.qwen_oracle_gates import qwen_oracle_gate_signature
from utils.seed import set_seeds


def parse_args():
    parser = argparse.ArgumentParser(description="Check Qwen differentiable adapter parity")
    parser.add_argument("--method", default="dm_qwen_vl_oracle_centroid")
    parser.add_argument(
        "--config", default="config/methods/dm_qwen_vl_oracle_centroid.yaml"
    )
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--min-embedding-cosine", type=float, default=0.999)
    parser.add_argument("--max-pixel-abs", type=float, default=0.25)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--json-path", default=None)
    return parser.parse_args()


def _balanced_batch(dataset, num_classes: int, batch_size: int) -> torch.Tensor:
    images = extract_all_images(dataset)
    labels = torch.as_tensor(dataset.targets, dtype=torch.long)
    chosen = []
    for class_idx in range(num_classes):
        matches = torch.nonzero(labels == class_idx).flatten()
        if matches.numel() == 0:
            raise RuntimeError(f"test class {class_idx} is empty")
        chosen.append(int(matches[0]))
        if len(chosen) == batch_size:
            break
    if len(chosen) < batch_size:
        used = set(chosen)
        for index in range(len(dataset)):
            if index not in used:
                chosen.append(index)
                if len(chosen) == batch_size:
                    break
    if len(chosen) < batch_size:
        raise ValueError(f"batch_size={batch_size} exceeds test size={len(dataset)}")
    return images[torch.tensor(chosen[:batch_size], dtype=torch.long)]


def _layout_batch(
    dataset,
    num_classes: int,
    batch_size: int,
    *,
    input_layout: str,
    mosaic_factor: int,
) -> torch.Tensor:
    """Build the actual visual layout exercised by the formal configuration."""
    if input_layout == "single":
        return _balanced_batch(dataset, num_classes, batch_size)
    if input_layout != "same_class_mosaic":
        raise ValueError(f"unsupported Qwen input_layout={input_layout!r}")
    factor = int(mosaic_factor)
    if factor < 1:
        raise ValueError("mosaic_factor must be positive")
    images = extract_all_images(dataset)
    labels = torch.as_tensor(dataset.targets, dtype=torch.long)
    source_count = int(batch_size) * factor * factor
    for class_idx in range(num_classes):
        class_indices = torch.nonzero(labels == class_idx).flatten()
        if class_indices.numel() >= source_count:
            sources = images.index_select(0, class_indices[:source_count])
            return compose_same_class_mosaics(sources, factor=factor)
    raise ValueError(
        f"no class contains {source_count} images required for "
        f"batch_size={batch_size}, mosaic_factor={factor}"
    )


def main():
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    cfg = load_method_config(
        args.method,
        user_config=args.config,
        overrides=args.override,
    )
    set_seeds(int(cfg["seed"]))
    print_profiling_banner()
    with nvtx_range("smoke_qwen.load_dataset"):
        info = load_dataset(
            cfg["dataset"], cfg["data_path"], normalization=cfg.get("normalization")
        )
    channel, im_size, num_classes, _names, mean, std, _train, test = info
    if channel != 3:
        raise ValueError("Qwen adapter smoke requires RGB data")
    qcfg = cfg["qwen_oracle"]
    images = _layout_batch(
        test,
        num_classes,
        args.batch_size,
        input_layout=str(qcfg["input_layout"]),
        mosaic_factor=int(qcfg["mosaic_factor"]),
    )

    with profile_run("smoke_qwen_vl_adapter", enabled=True if args.profile else None):
        with nvtx_range("smoke_qwen.build_model", color="blue"):
            embedder = QwenVLEmbedder(
                model_id=str(qcfg["model_id"]),
                revision=str(qcfg["revision"]),
                model_path=str(qcfg["model_path"]),
                device=args.device,
                instruction=str(qcfg["instruction"]),
                output_dim=int(qcfg["output_dim"]),
                max_length=int(qcfg["max_length"]),
                image_min_pixels=int(qcfg["image_min_pixels"]),
                image_max_pixels=int(qcfg["image_max_pixels"]),
                input_mean=tuple(float(value) for value in mean),
                input_std=tuple(float(value) for value in std),
            )
        with nvtx_range("smoke_qwen.pixel_parity", color="yellow"):
            metadata = embedder._metadata(
                len(images), int(images.shape[-2]), int(images.shape[-1])
            )
            # Metadata is built once using a shape-matched dummy image; it
            # must nevertheless be exactly what the released processor emits
            # for the actual sample batch.  Check all token-side fields before
            # substituting only pixel_values with the differentiable tensor.
            reference_inputs = embedder._reference_inputs(images)
            metadata_matches = {
                key: bool(torch.equal(metadata[key].cpu(), reference_inputs[key].cpu()))
                for key in ("input_ids", "attention_mask", "image_grid_thw")
            }
            if not all(metadata_matches.values()):
                raise RuntimeError(
                    "Qwen token metadata differs between the official and "
                    "differentiable preprocessing paths: "
                    f"{metadata_matches}"
                )
            differentiable_images = images.to(args.device).requires_grad_(True)
            differentiable_pixels = embedder._differentiable_pixels(
                differentiable_images, metadata
            )
            reference_pixels = reference_inputs["pixel_values"].to(args.device)
            if differentiable_pixels.shape != reference_pixels.shape:
                raise RuntimeError(
                    "Qwen pixel shape mismatch: "
                    f"differentiable={tuple(differentiable_pixels.shape)} "
                    f"official={tuple(reference_pixels.shape)}"
                )
            pixel_delta = (differentiable_pixels.float() - reference_pixels.float()).abs()
        with nvtx_range("smoke_qwen.embedding_parity", color="green"):
            reference_embeddings = embedder.reference_embeddings(images)
            differentiable_embeddings = embedder(differentiable_images)
            cosine = F.cosine_similarity(
                differentiable_embeddings, reference_embeddings, dim=1
            )
        with nvtx_range("smoke_qwen.input_gradient", color="red"):
            probe_loss = differentiable_embeddings[:, 0].sum()
            input_gradient = torch.autograd.grad(probe_loss, differentiable_images)[0]

    grid = metadata["image_grid_thw"]
    processor = getattr(embedder.processor, "image_processor", embedder.processor)
    merge_size = int(getattr(processor, "merge_size", 2))
    patches_per_image = int(grid[0].prod())
    visual_tokens_per_image = patches_per_image // (merge_size * merge_size)
    report = {
        "source_image_hw": list(images.shape[-2:]),
        "input_layout": qcfg["input_layout"],
        "mosaic_factor": int(qcfg["mosaic_factor"]),
        "image_grid_thw": grid[0].tolist(),
        "patches_per_image": patches_per_image,
        "visual_tokens_per_image": visual_tokens_per_image,
        "pixel_max_abs": float(pixel_delta.max().cpu()),
        "pixel_mean_abs": float(pixel_delta.mean().cpu()),
        "embedding_cosine_min": float(cosine.min().cpu()),
        "embedding_cosine_mean": float(cosine.mean().cpu()),
        "input_gradient_norm": float(torch.linalg.vector_norm(input_gradient).cpu()),
        "input_gradient_finite": bool(torch.isfinite(input_gradient).all().cpu()),
        "metadata_exact": metadata_matches,
        "preflight_config_signature": qwen_oracle_gate_signature(cfg),
        "embedder_provenance": embedder.provenance(),
        "thresholds": {
            "min_embedding_cosine": args.min_embedding_cosine,
            "max_pixel_abs": args.max_pixel_abs,
        },
    }
    print(json.dumps(report, indent=2))
    if report["pixel_max_abs"] > args.max_pixel_abs:
        raise RuntimeError(
            f"Qwen pixel parity failed: {report['pixel_max_abs']:.6g} > "
            f"{args.max_pixel_abs:.6g}"
        )
    if report["embedding_cosine_min"] < args.min_embedding_cosine:
        raise RuntimeError(
            "Qwen embedding parity failed: "
            f"{report['embedding_cosine_min']:.6g} < {args.min_embedding_cosine:.6g}"
        )
    if not report["input_gradient_finite"] or report["input_gradient_norm"] <= 0.0:
        raise RuntimeError("Qwen adapter produced an invalid synthetic-image gradient")
    report["gate_passed"] = True
    if args.json_path:
        output = Path(args.json_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + f".tmp.{os.getpid()}")
        temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, output)


if __name__ == "__main__":
    main()
