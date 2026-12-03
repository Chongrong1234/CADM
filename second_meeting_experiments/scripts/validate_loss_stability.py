"""Fail-fast stability gate for condensation loss histories.

This does not claim that a decreasing optimization loss proves downstream
accuracy.  It checks the narrower engineering question raised in the meeting:
whether lr=1.0/momentum produced NaN/Inf or an obvious numerical explosion,
and writes head/tail/peak diagnostics for the report.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.profiling import nvtx_range


def analyze(
    records: list[dict],
    *,
    field: str,
    window: int,
    max_abs: float,
    max_spike_ratio: float,
) -> dict:
    if not records:
        raise ValueError("loss history is empty")
    values = [float(row[field]) for row in records]
    if not all(math.isfinite(value) for value in values):
        raise FloatingPointError(f"{field} contains NaN or Inf")
    if any(value < 0 for value in values):
        raise FloatingPointError(f"{field} contains a negative squared-matching loss")
    if max(values) > max_abs:
        raise FloatingPointError(
            f"{field} peak {max(values):.6g} exceeds max_abs={max_abs:.6g}"
        )
    count = min(max(1, int(window)), len(values))
    head = statistics.median(values[:count])
    tail = statistics.median(values[-count:])
    denominator = max(head, 1e-12)
    spike_ratio = max(values) / denominator
    if spike_ratio > max_spike_ratio:
        raise FloatingPointError(
            f"{field} peak/head ratio {spike_ratio:.6g} exceeds "
            f"max_spike_ratio={max_spike_ratio:.6g}"
        )
    return {
        "field": field,
        "steps": len(values),
        "head_median": head,
        "tail_median": tail,
        "tail_to_head_ratio": tail / denominator,
        "minimum": min(values),
        "maximum": max(values),
        "peak_to_head_ratio": spike_ratio,
        "finite": True,
        "passed": True,
        "thresholds": {
            "window": count,
            "max_abs": max_abs,
            "max_spike_ratio": max_spike_ratio,
        },
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Validate condensation loss stability")
    parser.add_argument("--history", required=True)
    parser.add_argument("--field", default="loss")
    parser.add_argument("--window", type=int, default=100)
    parser.add_argument("--max-abs", type=float, default=1.0e6)
    parser.add_argument("--max-spike-ratio", type=float, default=1.0e3)
    parser.add_argument("--out", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    with nvtx_range("validate_loss_stability.load"):
        with open(args.history, encoding="utf-8") as file:
            records = json.load(file)
        result = analyze(
            records,
            field=args.field,
            window=args.window,
            max_abs=args.max_abs,
            max_spike_ratio=args.max_spike_ratio,
        )
    print(json.dumps(result, ensure_ascii=False, indent=1))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as file:
            json.dump(result, file, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
