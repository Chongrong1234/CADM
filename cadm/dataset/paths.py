"""Dataset naming and local-root resolution without importing torch."""

from pathlib import Path

DATASET_ALIASES = {
    "cifar10": "CIFAR10",
    "cifar-10": "CIFAR10",
    "cifar100": "CIFAR100",
    "cifar-100": "CIFAR100",
    "svhn": "SVHN",
    "tinyimagenet": "TinyImageNet",
    "tiny-imagenet-200": "TinyImageNet",
    "mnist": "MNIST",
}

LOCAL_DIR_HINTS = {
    "CIFAR10": ["cifar-10", "CIFAR10"],
    "CIFAR100": ["cifar-100", "CIFAR100"],
    "SVHN": [],
    "TinyImageNet": ["tiny-imagenet-200", "TinyImageNet", "tinyimagenet"],
    "MNIST": [],
}


def normalize_name(name: str) -> str:
    return DATASET_ALIASES.get(name.strip().lower(), name)


def resolve_data_path(name: str, data_path: str) -> str:
    base = Path(data_path)
    if base.exists():
        for hint in LOCAL_DIR_HINTS.get(name, [name]):
            candidate = base / hint
            if candidate.exists():
                return str(candidate)
    return data_path
