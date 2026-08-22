"""Inspect local real-dataset files without importing torch."""

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from dataset.paths import default_data_root, normalize_name, resolve_data_path


def _ready(name: str, data_path: str) -> bool:
    root = os.path.join(data_path, "tiny-imagenet-200")
    checks = {
        "CIFAR10": [
            os.path.join(data_path, "cifar-10", "cifar-10-batches-py", "data_batch_1"),
            os.path.join(data_path, "cifar-10", "cifar-10-batches-py", "test_batch"),
        ],
        "CIFAR100": [
            os.path.join(data_path, "cifar-100", "cifar-100-python", "train"),
            os.path.join(data_path, "cifar-100", "cifar-100-python", "test"),
        ],
        "SVHN": [
            os.path.join(data_path, "train_32x32.mat"),
            os.path.join(data_path, "test_32x32.mat"),
        ],
        "TinyImageNet": [
            os.path.join(root, "val", "val_annotations.txt"),
            os.path.join(root, "train"),
        ],
        "MNIST": [
            os.path.join(data_path, "MNIST", "raw", "train-images-idx3-ubyte"),
            os.path.join(data_path, "MNIST", "raw", "t10k-images-idx3-ubyte"),
        ],
    }
    return all(os.path.exists(path) for path in checks[name])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", default=None,
                        help="data root; defaults to $CADM_DATA_ROOT or the built-in default")
    parser.add_argument("--datasets", nargs="+",
                        default=["CIFAR10", "CIFAR100", "SVHN", "TinyImageNet", "MNIST"])
    args = parser.parse_args()
    data_path = args.data_path or str(default_data_root())
    for raw in args.datasets:
        name = normalize_name(raw)
        resolved = resolve_data_path(name, data_path)
        print(f"{raw:14s} -> {name:12s} root={resolved} ready={_ready(name, data_path)}")


if __name__ == "__main__":
    main()
