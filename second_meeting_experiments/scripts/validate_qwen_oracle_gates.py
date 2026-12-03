"""Validate immutable Qwen Oracle preflight evidence before a formal queue."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.config import load_method_config
from utils.qwen_oracle_gates import qwen_oracle_gate_signature


def _load_json(path: str) -> dict:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    with open(source, encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, dict):
        raise RuntimeError(f"gate report must be a JSON object: {source}")
    return payload


def _finite_positive(value: object, name: str, *, allow_zero: bool = False) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        raise RuntimeError(f"{name} must be finite, got {value!r}")
    if value < 0.0 or (not allow_zero and value == 0.0):
        raise RuntimeError(f"{name} must be {'non-negative' if allow_zero else 'positive'}, got {value}")
    return float(value)


def _validate_cache(path: str, cfg: dict) -> None:
    """Fail before queue launch when the cache is obviously stale or malformed.

    The distiller performs the authoritative dataset-fingerprint and full
    embedder-provenance check when it constructs the method.  This lightweight
    check catches the common v1/v2/stale-path mistake before the first 20k run.
    """
    cache_path = Path(path)
    if not cache_path.is_file():
        raise FileNotFoundError(cache_path)
    payload = torch.load(cache_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise RuntimeError(f"centroid cache must be a mapping: {cache_path}")
    if payload.get("cache_schema_version") != 4:
        raise RuntimeError(
            f"centroid cache schema must be 4, got {payload.get('cache_schema_version')!r}: "
            f"{cache_path}"
        )
    qcfg = cfg["qwen_oracle"]
    expected = {
        "model_id": qcfg["model_id"],
        "revision": qcfg["revision"],
        "output_dim": int(qcfg["output_dim"]),
        "centroid_algorithm_version": qcfg["centroid_algorithm_version"],
        "normalization": cfg.get("normalization", "default"),
        "dataset": cfg["dataset"],
        "split": "test",
        "instruction": qcfg["instruction"],
        "input_layout": qcfg["input_layout"],
        "mosaic_factor": int(qcfg["mosaic_factor"]),
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise RuntimeError(
                f"centroid cache metadata mismatch for {key}: "
                f"expected {value!r}, got {payload.get(key)!r}"
            )
    centroids = payload.get("centroids")
    expected_shape = (10, int(qcfg["output_dim"]))
    if not isinstance(centroids, torch.Tensor) or tuple(centroids.shape) != expected_shape:
        raise RuntimeError(
            f"centroid cache shape must be {expected_shape}, got "
            f"{getattr(centroids, 'shape', None)!r}"
        )
    if not torch.isfinite(centroids).all():
        raise RuntimeError(f"centroid cache contains non-finite values: {cache_path}")
    norms = centroids.norm(p=2, dim=1)
    if not torch.allclose(norms, torch.ones_like(norms), atol=5e-5, rtol=0.0):
        raise RuntimeError(f"centroid cache rows are not L2-normalized: {cache_path}")
    for key in ("source_class_counts", "class_counts"):
        counts = payload.get(key)
        if not isinstance(counts, list) or len(counts) != 10 or any(int(v) <= 0 for v in counts):
            raise RuntimeError(f"centroid cache has invalid {key}: {cache_path}")
    fingerprint = payload.get("dataset_fingerprint")
    provenance = payload.get("embedder_provenance")
    if not isinstance(fingerprint, str) or len(fingerprint) != 64:
        raise RuntimeError(f"centroid cache has no valid dataset fingerprint: {cache_path}")
    if not isinstance(provenance, dict) or not provenance.get("adapter_sha256"):
        raise RuntimeError(f"centroid cache has incomplete embedder provenance: {cache_path}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", default="dm_qwen_vl_oracle_centroid")
    parser.add_argument("--config", default="config/methods/dm_qwen_vl_oracle_centroid.yaml")
    parser.add_argument("--cache", required=True, help="signed Qwen test-centroid cache")
    parser.add_argument("--parity-json", required=True)
    parser.add_argument("--preflight-diagnostics", required=True)
    parser.add_argument("--short-run-json", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_method_config(args.method, user_config=args.config)
    _validate_cache(args.cache, cfg)
    signature = qwen_oracle_gate_signature(cfg)
    parity = _load_json(args.parity_json)
    diagnostics = _load_json(args.preflight_diagnostics)
    short_run = _load_json(args.short_run_json)

    if parity.get("gate_passed") is not True:
        raise RuntimeError("adapter parity report does not attest a passed gate")
    if parity.get("preflight_config_signature") != signature:
        raise RuntimeError("adapter parity report was produced by a different Qwen configuration")
    thresholds = parity.get("thresholds")
    if not isinstance(thresholds, dict):
        raise RuntimeError("adapter parity report has no threshold record")
    max_pixel_threshold = _finite_positive(
        thresholds.get("max_pixel_abs"), "thresholds.max_pixel_abs", allow_zero=True
    )
    min_cosine_threshold = _finite_positive(
        thresholds.get("min_embedding_cosine"), "thresholds.min_embedding_cosine"
    )
    # The formal queue accepts the documented gate or a stricter invocation,
    # never a smoke run weakened by a loose command-line threshold.
    if max_pixel_threshold > 0.25 or min_cosine_threshold < 0.999:
        raise RuntimeError("adapter parity thresholds are weaker than the formal gate")
    pixel_max_abs = _finite_positive(
        parity.get("pixel_max_abs"), "pixel_max_abs", allow_zero=True
    )
    embedding_cosine_min = _finite_positive(
        parity.get("embedding_cosine_min"), "embedding_cosine_min"
    )
    if pixel_max_abs > max_pixel_threshold:
        raise RuntimeError("adapter parity report exceeds its pixel threshold")
    if embedding_cosine_min < min_cosine_threshold:
        raise RuntimeError("adapter parity report falls below its cosine threshold")
    _finite_positive(parity.get("input_gradient_norm"), "input_gradient_norm")
    if parity.get("input_gradient_finite") is not True:
        raise RuntimeError("adapter parity report has a non-finite input gradient")
    metadata_exact = parity.get("metadata_exact")
    required_metadata = {"input_ids", "attention_mask", "image_grid_thw"}
    if not isinstance(metadata_exact, dict) or {
        key for key in required_metadata if metadata_exact.get(key) is not True
    }:
        raise RuntimeError("adapter parity report does not prove exact token metadata parity")

    if diagnostics.get("preflight_config_signature") != signature:
        raise RuntimeError("one-iteration diagnostic was produced by a different Qwen configuration")
    if diagnostics.get("oracle_lambda") != cfg["qwen_oracle"]["lambda"]:
        raise RuntimeError("one-iteration diagnostic has a different Qwen lambda")
    if diagnostics.get("weighted_qwen_to_dm_formula") != "abs(lambda)*norm(g_qwen)/norm(g_dm)":
        raise RuntimeError("one-iteration diagnostic has an unexpected gradient-ratio formula")
    records = diagnostics.get("records")
    if not isinstance(records, list) or not records:
        raise RuntimeError("one-iteration diagnostic contains no records")
    record = records[0]
    ratio = _finite_positive(
        record.get("weighted_qwen_to_dm_grad_ratio"),
        "weighted_qwen_to_dm_grad_ratio",
        allow_zero=True,
    )
    _finite_positive(record.get("dm_grad_norm"), "dm_grad_norm")
    _finite_positive(record.get("qwen_grad_norm"), "qwen_grad_norm", allow_zero=True)
    if short_run.get("gate_passed") is not True:
        raise RuntimeError("short-run report does not attest a passed gate")
    if short_run.get("preflight_config_signature") != signature:
        raise RuntimeError("short-run report was produced by a different Qwen configuration")
    short_iterations = short_run.get("iterations")
    if not isinstance(short_iterations, int) or short_iterations < 10:
        raise RuntimeError("short-run report contains fewer than 10 checked iterations")
    print(
        "[qwen-gate] passed "
        f"signature={signature} weighted_qwen_to_dm_grad_ratio={ratio:.6g}"
    )
    if ratio < 1e-4:
        print(
            "[qwen-gate] warning: Qwen weighted gradient is below 1e-4 of DM; "
            "record and discuss this magnitude before interpreting results."
        )


if __name__ == "__main__":
    main()
