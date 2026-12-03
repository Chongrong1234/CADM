"""Plot train/test loss and accuracy curves from an evaluation JSON.

The JSON must be produced by ``scripts/evaluate_synthetic.py`` after the
second-meeting curve update and contain ``curves[ARCH][REPEAT]``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils.profiling import nvtx_range


def _load_curve(path: str, architecture: str, repeat: int) -> list[dict]:
    with open(path, encoding="utf-8") as stream:
        payload = json.load(stream)
    paper_curve = payload.get("curve")
    if payload.get("protocol") == "official_rded_paper_retraining":
        if not isinstance(paper_curve, list) or not paper_curve:
            raise RuntimeError("RDED paper evaluation JSON contains no curve")
        return paper_curve
    curves = payload.get("curves")
    if not isinstance(curves, dict) or architecture not in curves:
        raise RuntimeError(
            f"evaluation JSON has no curve for {architecture!r}; available="
            f"{sorted(curves or {})}"
        )
    repetitions = curves[architecture]
    if not isinstance(repetitions, list) or not 0 <= repeat < len(repetitions):
        raise RuntimeError(
            f"repeat index {repeat} is unavailable for {architecture!r}"
        )
    curve = repetitions[repeat]
    if not isinstance(curve, list) or not curve:
        raise RuntimeError("selected evaluation curve is empty")
    return curve


def plot_curve(curve: list[dict], output: str, *, title: str) -> None:
    epochs = [int(row["epoch"]) for row in curve]
    test_rows = [row for row in curve if "test_loss" in row]
    if not test_rows:
        raise RuntimeError(
            "evaluation curve contains no test-loss points; rerun with "
            "--test-interval smaller than or equal to the epoch count"
        )

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    axes[0].plot(epochs, [row["train_loss"] for row in curve], label="train loss")
    axes[0].plot(
        [row["epoch"] for row in test_rows],
        [row["test_loss"] for row in test_rows],
        marker="o",
        markersize=2.5,
        label="test loss",
    )
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("cross entropy")
    axes[0].set_title("Loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(epochs, [row["train_top1"] for row in curve], label="train top1")
    axes[1].plot(
        [row["epoch"] for row in test_rows],
        [row["test_top1"] for row in test_rows],
        marker="o",
        markersize=2.5,
        label="test top1",
    )
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy percent")
    axes[1].set_ylim(0, 100)
    axes[1].set_title("Accuracy")
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    figure.suptitle(title)
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=180)
    plt.close(figure)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-json", required=True)
    parser.add_argument("--arch", default="ConvNet3IN")
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--output", required=True)
    parser.add_argument("--title", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    with nvtx_range("plot_eval_curves.load"):
        curve = _load_curve(args.eval_json, args.arch, args.repeat)
    with nvtx_range("plot_eval_curves.render"):
        plot_curve(
            curve,
            args.output,
            title=args.title or f"{args.arch} repeat {args.repeat}",
        )
    print(args.output)


if __name__ == "__main__":
    main()
