"""Strictly validate an existing method artifact before a queue reuses it.

The second-meeting matrix is intentionally resumable, but a non-empty
``artifact.pt`` is not sufficient evidence that it was produced by the same
method/configuration.  This entrypoint reconstructs the exact strict config,
compares it with ``meta.json``, and verifies the saved distillation artifact's
shape, labels, finiteness, and normalized pixel bounds.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import method  # noqa: F401  Register aliases before canonicalization.
from registry import canonical_name
from utils.config import load_method_config, load_np_config
from utils.profiling import nvtx_range


def _without_runtime_config(cfg: Mapping[str, Any]) -> dict[str, Any]:
    normalized = dict(cfg)
    normalized.pop("dataset_info", None)
    return normalized


def _load_artifact(path: Path) -> Any:
    # Explicitly request the legacy object-loading behavior where supported;
    # method artifacts are trusted local files and contain a Python dict.
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # torch versions predating the weights_only argument
        return torch.load(path, map_location="cpu")


def _validate_distilled_images(
    artifact: Mapping[str, Any],
    *,
    meta_cfg: Mapping[str, Any],
) -> None:
    if "images" not in artifact or "labels" not in artifact:
        raise RuntimeError("artifact does not contain distiller images and labels")
    images = torch.as_tensor(artifact["images"])
    labels = torch.as_tensor(artifact["labels"])
    if images.ndim != 4:
        raise RuntimeError(f"artifact images must be [N,C,H,W], got {tuple(images.shape)}")
    if labels.ndim != 1 or labels.shape[0] != images.shape[0]:
        raise RuntimeError("artifact labels must be one-dimensional and match images")
    if not torch.isfinite(images).all():
        raise RuntimeError("artifact images contain NaN or Inf")

    info = meta_cfg.get("dataset_info")
    if not isinstance(info, Mapping):
        raise RuntimeError("meta config is missing dataset_info")
    num_classes = int(info["num_classes"])
    ipc = int(meta_cfg["ipc"])
    expected_count = num_classes * ipc
    if images.shape[0] != expected_count:
        raise RuntimeError(
            f"artifact has {images.shape[0]} images, expected {num_classes}*{ipc}={expected_count}"
        )
    expected_labels = torch.arange(num_classes, dtype=torch.long).repeat_interleave(ipc)
    if not torch.equal(labels.to(torch.long).cpu(), expected_labels):
        raise RuntimeError("artifact labels are not in the required class-major IPC layout")

    mean = torch.as_tensor(info["mean"], dtype=images.dtype).view(1, -1, 1, 1)
    std = torch.as_tensor(info["std"], dtype=images.dtype).view(1, -1, 1, 1)
    lower = (torch.zeros_like(mean) - mean) / std
    upper = (torch.ones_like(mean) - mean) / std
    tolerance = 1e-5
    if bool((images < lower - tolerance).any()) or bool((images > upper + tolerance).any()):
        raise RuntimeError("artifact images fall outside the legal normalized pixel interval")


def validate_resume(
    *,
    method_name: str,
    config_path: str | None,
    overrides: list[str],
    np_config: str | None,
    np_overrides: list[str],
    amp: bool,
    artifact_path: str,
) -> dict[str, Any]:
    artifact = Path(artifact_path)
    meta_path = artifact.with_name("meta.json")
    if not artifact.is_file() or artifact.stat().st_size == 0:
        raise RuntimeError(f"artifact is missing or empty: {artifact}")
    if not meta_path.is_file() or meta_path.stat().st_size == 0:
        raise RuntimeError(f"metadata is missing or empty: {meta_path}")

    expected_cfg = load_method_config(method_name, config_path, overrides)
    if amp:
        expected_cfg["amp"] = True
    if np_config:
        expected_cfg["np"] = load_np_config(np_config, expected_cfg, np_overrides)

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    expected_method = canonical_name(method_name)
    if meta.get("method") != expected_method:
        raise RuntimeError(
            f"metadata method {meta.get('method')!r} does not match {expected_method!r}"
        )
    actual_cfg = meta.get("config")
    if not isinstance(actual_cfg, Mapping):
        raise RuntimeError("meta.json does not contain a config mapping")
    if _without_runtime_config(actual_cfg) != _without_runtime_config(expected_cfg):
        raise RuntimeError(
            "existing artifact config does not exactly match the requested run; "
            "use a new run_tag or explicitly dispose of the stale run"
        )

    payload = _load_artifact(artifact)
    if not isinstance(payload, Mapping):
        raise RuntimeError("artifact payload must be a mapping")
    _validate_distilled_images(payload, meta_cfg=actual_cfg)
    return {
        "artifact": str(artifact),
        "meta": str(meta_path),
        "method": expected_method,
        "dataset": expected_cfg["dataset"],
        "ipc": int(expected_cfg["ipc"]),
        "seed": int(expected_cfg["seed"]),
        "validated": True,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument("--np", dest="np_config", default=None)
    parser.add_argument("--np-override", action="append", default=[])
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--artifact", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with nvtx_range("validate_run_resume"):
        result = validate_resume(
            method_name=args.method,
            config_path=args.config,
            overrides=args.override,
            np_config=args.np_config,
            np_overrides=args.np_override,
            amp=args.amp,
            artifact_path=args.artifact,
        )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
