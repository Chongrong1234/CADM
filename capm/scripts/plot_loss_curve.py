"""Plot CAPM history.json loss curves."""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args():
    parser = argparse.ArgumentParser(description="Plot CAPM loss history")
    parser.add_argument("--history", required=True, help="path to history.json")
    parser.add_argument("--out", default=None, help="output PNG path")
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.history, encoding="utf-8") as file:
        history = json.load(file)
    if not history:
        raise ValueError(f"empty history: {args.history}")

    iterations = [item["iter"] for item in history]
    loss = [item["loss"] for item in history]
    dm = [item["l_dm"] for item in history]
    np_loss = [item["l_np"] for item in history]

    out = args.out or os.path.join(os.path.dirname(args.history), "loss_curve.png")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)

    plt.figure(figsize=(7, 4))
    plt.plot(iterations, loss, marker="o", label="loss")
    plt.plot(iterations, dm, marker="o", label="l_dm")
    plt.plot(iterations, np_loss, marker="o", label="l_np")
    plt.xlabel("iteration")
    plt.ylabel("value")
    plt.title("CAPM loss")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out, dpi=160)
    print(out)


if __name__ == "__main__":
    main()
