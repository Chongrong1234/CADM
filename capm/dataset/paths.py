"""Fixed dataset roots under /root/autodl-tmp without importing torch."""

from pathlib import Path

DATA_ROOT = Path("/root/autodl-tmp")

DATASET_DIRS = {
    "CIFAR10": "cifar-10",
    "CIFAR100": "cifar-100",
    "SVHN": "",
    "TinyImageNet": "tiny-imagenet-200",
    "MNIST": "",
}


def normalize_name(name: str) -> str:
    name = name.strip()
    if name not in DATASET_DIRS:
        choices = ", ".join(sorted(DATASET_DIRS))
        raise ValueError(f"数据集名称必须使用标准名：{choices}，收到 {name!r}")
    return name


def resolve_data_path(name: str, data_path: str = str(DATA_ROOT)) -> str:
    """Resolve the configured dataset root by fixed per-dataset layout."""
    name = normalize_name(name)
    root = Path(data_path or DATA_ROOT)
    rel = DATASET_DIRS[name]
    return str(root / rel) if rel else str(root)
