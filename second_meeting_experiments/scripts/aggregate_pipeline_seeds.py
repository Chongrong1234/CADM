"""Aggregate exactly three complete-pipeline seed evaluations.

The project protocol takes one ``accs.<arch>`` scalar from each seed JSON and
reports the arithmetic mean plus *sample* standard deviation (ddof=1).  This
script deliberately rejects duplicate/missing seeds and never treats repeated
evaluation of one synthetic set as uncertainty.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.profiling import nvtx_range


def _seed_from_path(path: str) -> int:
    matches = re.findall(r"seed(\d+)", os.path.basename(path))
    if len(matches) != 1:
        raise ValueError(f"expected exactly one seed<number> token in {path}")
    return int(matches[0])


def aggregate(paths: list[str], *, arch: str, expected_seeds: list[int]) -> dict:
    by_seed: dict[int, float] = {}
    sources: dict[int, str] = {}
    for path in paths:
        seed = _seed_from_path(path)
        if seed in by_seed:
            raise ValueError(f"duplicate pipeline seed {seed}: {sources[seed]} and {path}")
        with open(path, encoding="utf-8") as file:
            payload = json.load(file)
        try:
            value = float(payload["accs"][arch])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path} lacks numeric accs.{arch}") from exc
        by_seed[seed] = value
        sources[seed] = path
    if sorted(by_seed) != sorted(expected_seeds):
        raise ValueError(
            f"pipeline seeds must be {sorted(expected_seeds)}, got {sorted(by_seed)}"
        )
    values = [by_seed[seed] for seed in expected_seeds]
    return {
        "arch": arch,
        "seeds": expected_seeds,
        "values": values,
        "mean": statistics.fmean(values),
        "sample_std": statistics.stdev(values),
        "display": f"{statistics.fmean(values):.2f} ± {statistics.stdev(values):.2f}",
        "sources": [sources[seed] for seed in expected_seeds],
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Aggregate 3-seed CADM results")
    parser.add_argument("--glob", dest="pattern", required=True)
    parser.add_argument("--arch", default="ConvNet3IN")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--out", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    with nvtx_range("aggregate_pipeline_seeds.load"):
        paths = sorted(glob.glob(args.pattern))
        result = aggregate(paths, arch=args.arch, expected_seeds=args.seeds)
    print(result["display"])
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as file:
            json.dump(result, file, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
