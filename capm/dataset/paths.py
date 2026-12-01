"""Dataset root resolution without importing torch.

数据根目录优先级：显式参数 > CADM_DATA_ROOT 环境变量 > 内置默认路径。
"""

import os
from pathlib import Path

ENV_DATA_ROOT = "CADM_DATA_ROOT"
DEFAULT_DATA_ROOT = Path(
    os.environ.get(
        "CADM_DEFAULT_DATA_ROOT",
        "/mnt/data2/dynasty/CADM_data" if os.name != "nt" else "data",
    )
)

DATASET_DIRS = {
    "CIFAR10": "cifar-10",
    "CIFAR100": "cifar-100",
    "SVHN": "",
    "TinyImageNet": "tiny-imagenet-200",
    "MNIST": "",
}


def default_data_root() -> Path:
    """数据根目录：CADM_DATA_ROOT 环境变量优先，否则回退内置默认路径。"""
    return Path(os.environ.get(ENV_DATA_ROOT) or DEFAULT_DATA_ROOT)


def normalize_name(name: str) -> str:
    name = name.strip()
    if name not in DATASET_DIRS:
        choices = ", ".join(sorted(DATASET_DIRS))
        raise ValueError(f"数据集名称必须使用标准名：{choices}，收到 {name!r}")
    return name


def resolve_data_path(name: str, data_path: str | os.PathLike | None = None) -> str:
    """Resolve the configured dataset root by fixed per-dataset layout."""
    name = normalize_name(name)
    root = Path(data_path) if data_path else default_data_root()
    rel = DATASET_DIRS[name]
    return str(root / rel) if rel else str(root)
