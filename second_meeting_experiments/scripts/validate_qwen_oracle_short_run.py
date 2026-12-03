"""Validate the 10--100 step Qwen Oracle numerical/performance preflight."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from utils.qwen_oracle_gates import qwen_oracle_gate_signature
from utils.config import load_method_config


def _read_json(path: str) -> object:
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def _finite(value: object, field: str) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        raise RuntimeError(f"{field} must be finite, got {value!r}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", default="dm_qwen_vl_oracle_centroid")
    parser.add_argument("--config", default="config/methods/dm_qwen_vl_oracle_centroid.yaml")
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--meta", default=None)
    parser.add_argument("--history", required=True)
    parser.add_argument("--diagnostics", required=True)
    parser.add_argument("--report-json", required=True)
    parser.add_argument("--min-iterations", type=int, default=10)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.min_iterations < 1:
        raise ValueError("--min-iterations must be positive")
    cfg = load_method_config(args.method, user_config=args.config)
    signature = qwen_oracle_gate_signature(cfg)
    artifact = torch.load(args.artifact, map_location="cpu", weights_only=False)
    meta_path = Path(args.meta) if args.meta else Path(args.artifact).with_name("meta.json")
    meta = _read_json(str(meta_path))
    history = _read_json(args.history)
    diagnostics = _read_json(args.diagnostics)
    if not isinstance(history, list) or len(history) < args.min_iterations:
        raise RuntimeError(
            f"short run has {len(history) if isinstance(history, list) else 'invalid'} iterations; "
            f"requires at least {args.min_iterations}"
        )
    for row in history:
        if not isinstance(row, dict):
            raise RuntimeError("short-run history contains a non-object record")
        for field in ("loss", "l_dm", "l_qwen_oracle"):
            _finite(row.get(field), f"history.{field}")
    if diagnostics.get("preflight_config_signature") != signature:
        raise RuntimeError("short-run diagnostics were produced by a different Qwen configuration")
    records = diagnostics.get("records")
    if not isinstance(records, list) or not records:
        raise RuntimeError("short-run diagnostics contain no gradient records")
    for row in records:
        for field in ("dm_grad_norm", "qwen_grad_norm", "weighted_qwen_grad_norm", "grad_cosine"):
            _finite(row.get(field), f"diagnostics.{field}")
        ratio = row.get("weighted_qwen_to_dm_grad_ratio")
        if ratio is None:
            raise RuntimeError("short-run diagnostics have a zero/invalid DM gradient")
        _finite(ratio, "diagnostics.weighted_qwen_to_dm_grad_ratio")

    images = artifact.get("images") if isinstance(artifact, dict) else None
    if not isinstance(images, torch.Tensor) or images.ndim != 4:
        raise RuntimeError("short-run artifact lacks images[N,C,H,W]")
    runtime_info = meta.get("config", {}).get("dataset_info") if isinstance(meta, dict) else None
    if not isinstance(runtime_info, dict):
        raise RuntimeError("short-run meta.json lacks runtime dataset_info")
    mean = torch.as_tensor(runtime_info.get("mean"), dtype=torch.float32).view(1, -1, 1, 1)
    std = torch.as_tensor(runtime_info.get("std"), dtype=torch.float32).view(1, -1, 1, 1)
    if mean.shape[1] != images.shape[1] or torch.any(std <= 0):
        raise RuntimeError("short-run meta.json has invalid normalization statistics")
    lower = (0.0 - mean) / std
    upper = (1.0 - mean) / std
    if torch.any(images < lower) or torch.any(images > upper):
        raise RuntimeError("short-run final synthetic images escaped the legal normalized range")

    report = {
        "gate_passed": True,
        "preflight_config_signature": signature,
        "iterations": len(history),
        "gradient_records": len(records),
        "image_min": float(images.min()),
        "image_max": float(images.max()),
    }
    destination = Path(args.report_json)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, destination)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
