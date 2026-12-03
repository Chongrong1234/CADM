"""Convert selector indices into an image/label artifact for evaluation."""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataset import load_dataset
from utils.config import load_method_config


def parse_args():
    parser = argparse.ArgumentParser(description="Materialize selector artifact")
    parser.add_argument("--method", required=True)
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    overrides = []
    if args.seed is not None:
        overrides.append(f"seed={int(args.seed)}")
    cfg = load_method_config(args.method, overrides=overrides)
    _, _, _, _, _, _, dst_train, _ = load_dataset(
        cfg["dataset"],
        cfg["data_path"],
        normalization=cfg.get("normalization"),
    )
    # Selector artifacts contain numpy indices, which are not supported by
    # weights_only=True. These files are generated locally in this pipeline.
    artifact = torch.load(args.artifact, map_location="cpu", weights_only=False)
    indices = torch.as_tensor(artifact["indices"], dtype=torch.long)
    images = []
    labels = []
    for index in indices.tolist():
        image, label = dst_train[int(index)]
        images.append(torch.as_tensor(image))
        labels.append(int(label))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(
        {
            "images": torch.stack(images, dim=0),
            "labels": torch.as_tensor(labels, dtype=torch.long),
            "source_artifact": args.artifact,
            "indices": indices,
        },
        args.out,
    )
    print(f"[materialize_selector] {args.method}: {len(labels)} samples -> {args.out}")


if __name__ == "__main__":
    main()
