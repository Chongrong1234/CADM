"""Plot Qwen Task-Specific Loss and cosine diagnostics across steps."""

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
import numpy as np

from utils.profiling import nvtx_range


def _read_json(path: str):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def _validate_diagnostics(payload: dict) -> list[dict]:
    records = payload.get("records") if isinstance(payload, dict) else None
    if not isinstance(records, list) or not records:
        raise RuntimeError("diagnostics JSON contains no records")
    class_count = None
    for record in records:
        values = record.get("centroid_class_cosines")
        if not isinstance(values, list) or not values:
            raise RuntimeError("diagnostic record lacks centroid_class_cosines")
        if class_count is None:
            class_count = len(values)
        if len(values) != class_count:
            raise RuntimeError("diagnostic class cosine width changed between steps")
        if any(not -1.000001 <= float(value) <= 1.000001 for value in values):
            raise RuntimeError("centroid cosine is outside [-1,1]")
    return records


def plot_diagnostics(history_path: str, diagnostics_path: str, output_dir: str) -> list[Path]:
    history = _read_json(history_path)
    diagnostics_payload = _read_json(diagnostics_path)
    if not isinstance(history, list) or not history:
        raise RuntimeError("history JSON is empty")
    records = _validate_diagnostics(diagnostics_payload)
    oracle_lambda = float(diagnostics_payload["oracle_lambda"])
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    outputs = []

    steps = [int(row["iter"]) for row in history]
    figure, axis = plt.subplots(figsize=(8.5, 5), constrained_layout=True)
    axis.plot(steps, [row["loss"] for row in history], label="total")
    axis.plot(steps, [row["l_dm"] for row in history], label="DM")
    raw_task = [row["l_qwen_oracle"] for row in history]
    axis.plot(steps, raw_task, label="Task-Specific raw")
    axis.plot(steps, [oracle_lambda * value for value in raw_task], label="Task-Specific weighted")
    axis.set_xlabel("distillation step")
    axis.set_ylabel("loss")
    axis.set_yscale("symlog", linthresh=1e-6)
    axis.grid(alpha=0.25)
    axis.legend()
    axis.set_title("DM and Qwen Task-Specific Loss")
    loss_path = destination / "qwen_loss_curves.png"
    figure.savefig(loss_path, dpi=180)
    plt.close(figure)
    outputs.append(loss_path)

    diagnostic_steps = np.asarray([int(row["iter"]) for row in records])
    cosine_matrix = np.asarray(
        [row["centroid_class_cosines"] for row in records], dtype=np.float64
    ).T
    x_min = float(diagnostic_steps[0])
    x_max = float(diagnostic_steps[-1])
    if x_min == x_max:
        x_min -= 0.5
        x_max += 0.5
    figure, axis = plt.subplots(figsize=(9, 5), constrained_layout=True)
    image = axis.imshow(
        cosine_matrix,
        aspect="auto",
        interpolation="nearest",
        origin="lower",
        vmin=-1.0,
        vmax=1.0,
        cmap="coolwarm",
        extent=[x_min, x_max, -0.5, cosine_matrix.shape[0] - 0.5],
    )
    axis.set_xlabel("distillation step")
    axis.set_ylabel("class")
    axis.set_yticks(range(cosine_matrix.shape[0]))
    axis.set_title("Synthetic and Target Centroid Cosine")
    figure.colorbar(image, ax=axis, label="cosine similarity")
    heatmap_path = destination / "qwen_centroid_cosine_heatmap.png"
    figure.savefig(heatmap_path, dpi=180)
    plt.close(figure)
    outputs.append(heatmap_path)

    figure, axis = plt.subplots(figsize=(9, 5), constrained_layout=True)
    class_mean = cosine_matrix.mean(axis=0)
    class_min = cosine_matrix.min(axis=0)
    class_max = cosine_matrix.max(axis=0)
    axis.plot(diagnostic_steps, class_mean, label="class mean")
    axis.fill_between(
        diagnostic_steps,
        class_min,
        class_max,
        alpha=0.2,
        label="class min to max",
    )
    axis.plot(
        diagnostic_steps,
        [float(row["grad_cosine"]) for row in records],
        label="DM vs Task-Specific gradient",
    )
    axis.axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
    axis.set_ylim(-1.0, 1.0)
    axis.set_xlabel("distillation step")
    axis.set_ylabel("cosine similarity")
    axis.set_title("Cosine Similarity Across Distillation")
    axis.grid(alpha=0.25)
    axis.legend()
    lines_path = destination / "qwen_cosine_lines.png"
    figure.savefig(lines_path, dpi=180)
    plt.close(figure)
    outputs.append(lines_path)
    return outputs


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", required=True)
    parser.add_argument("--diagnostics", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    with nvtx_range("plot_qwen_diagnostics.render"):
        outputs = plot_diagnostics(args.history, args.diagnostics, args.output_dir)
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()
