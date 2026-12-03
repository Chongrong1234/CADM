"""Small, dependency-free signatures for Qwen Oracle preflight artifacts."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping


def qwen_oracle_gate_payload(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Return every configuration value that affects the parity/preflight gate."""
    qcfg = cfg["qwen_oracle"]
    return {
        "dataset": cfg["dataset"],
        "normalization": cfg.get("normalization"),
        "dm_recipe": {
            "ipc": cfg["ipc"],
            "model": cfg["model"],
            "init": cfg["init"],
            "image_momentum": cfg["image_momentum"],
            "dsa": cfg.get("dsa", False),
            "diffaug_impl": cfg.get("diffaug_impl"),
            "loss_reduction": cfg["loss_reduction"],
            "image_lr": cfg["distill"]["image_lr"],
            "batch_real_per_class": cfg["distill"]["batch_real_per_class"],
        },
        "initialization": {
            "strategy": cfg["init"],
            "cycle_size": cfg["initialization"]["cycle_size"],
            "distance": cfg["initialization"]["distance"],
            "batch_size": cfg["initialization"]["batch_size"],
        },
        "eval_recipe": {
            "scheduler": cfg["eval"]["scheduler"],
            "augment_train": cfg["eval"].get("augment_train", False),
        },
        "qwen_oracle": {
            key: qcfg[key]
            for key in (
                "model_id",
                "model_path",
                "revision",
                "instruction",
                "output_dim",
                "centroid_algorithm_version",
                "max_length",
                "image_min_pixels",
                "image_max_pixels",
                "lambda",
                "loss_reduction",
                "input_layout",
                "mosaic_factor",
                "syn_batch_size",
                "test_batch_size",
            )
        },
    }


def qwen_oracle_gate_signature(cfg: Mapping[str, Any]) -> str:
    """Stable SHA-256 signature shared by the smoke, preflight and queue gate."""
    encoded = json.dumps(
        qwen_oracle_gate_payload(cfg),
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
