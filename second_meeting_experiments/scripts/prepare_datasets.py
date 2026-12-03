"""Prepare experiment datasets under the resolved data root.

The script copies CIFAR archives from /root/autodl-pub when present, then uses
the project loader/torchvision to materialize the requested datasets.
"""

import argparse
import os
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataset import load_dataset
from dataset.paths import default_data_root


DATASETS = ["CIFAR10", "CIFAR100", "SVHN", "TinyImageNet", "MNIST"]

COPY_HINTS = {
    "CIFAR10": [("cifar-10", "cifar-10")],
    "CIFAR100": [("cifar-100", "cifar-100")],
}
TINY_URL = "https://cs231n.stanford.edu/tiny-imagenet-200.zip"


def _copy_existing(src_root: Path, dst_root: Path, dataset: str) -> None:
    for src_rel, dst_rel in COPY_HINTS.get(dataset, []):
        src = src_root / src_rel
        dst = dst_root / dst_rel
        if not src.exists() or dst.exists():
            continue
        print(f"[prepare] copy {src} -> {dst}")
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)


def _prepare_tiny_imagenet(data_path: Path) -> None:
    root = data_path / "tiny-imagenet-200"
    train_root = root / "train"
    complete = (
        root.exists()
        and (root / "val" / "val_annotations.txt").exists()
        and len(list(train_root.glob("n*"))) == 200
    )
    if complete:
        return

    archive = data_path / "tiny-imagenet-200.zip"
    if not root.exists():
        if not archive.exists():
            print(f"[prepare] download {TINY_URL} -> {archive}")
            urllib.request.urlretrieve(TINY_URL, archive)
    print(f"[prepare] extract {archive}")
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(data_path)

    val_root = root / "val"
    if not (val_root / "val_annotations.txt").exists() or not (val_root / "images").exists():
        raise FileNotFoundError(f"TinyImageNet val split is incomplete under {val_root}")
    print(f"[prepare] TinyImageNet ready at {root}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", default=None,
                        help="data root; defaults to $CADM_DATA_ROOT or the built-in default")
    parser.add_argument(
        "--source-path",
                        default=os.environ.get("CADM_SOURCE_DATA_ROOT", "/mnt/data2/dynasty/CADM_data"),
    )
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    args = parser.parse_args()

    data_path = Path(args.data_path) if args.data_path else default_data_root()
    source_path = Path(args.source_path)
    data_path.mkdir(parents=True, exist_ok=True)

    for name in args.datasets:
        _copy_existing(source_path, data_path, name)
        if name == "TinyImageNet":
            _prepare_tiny_imagenet(data_path)
        print(f"[prepare] materialize {name} under {data_path}")
        load_dataset(name, str(data_path))
        print(f"[prepare] done {name}")


if __name__ == "__main__":
    main()
