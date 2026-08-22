"""Real dataset loading."""

from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import datasets as tv_datasets
from torchvision import transforms

from .paths import normalize_name, resolve_data_path


class TinyImageNetValidation(Dataset):
    """TinyImageNet validation split backed by val_annotations.txt."""

    def __init__(self, root: str, transform):
        root_path = Path(root)
        train_root = root_path / "train"
        val_root = root_path / "val"
        self.classes = sorted(path.name for path in train_root.iterdir() if path.is_dir())
        self.class_to_idx = {name: index for index, name in enumerate(self.classes)}
        self.transform = transform
        self.samples = []
        with open(val_root / "val_annotations.txt", encoding="utf-8") as file:
            for line in file:
                image_name, class_name, *_ = line.rstrip("\n").split("\t")
                self.samples.append((
                    val_root / "images" / image_name,
                    self.class_to_idx[class_name],
                ))
        self.targets = torch.tensor([label for _, label in self.samples], dtype=torch.long)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, int(label)


def _load_tiny_imagenet(data_path: str):
    root = Path(data_path)
    train_root = root / "train"
    val_annotations = root / "val" / "val_annotations.txt"
    if not train_root.exists() or not val_annotations.exists():
        raise FileNotFoundError(
            f"TinyImageNet 不完整：需要 {train_root} 和 {val_annotations}"
        )

    channel = 3
    im_size = (32, 32)
    num_classes = 200
    mean = (0.4802, 0.4481, 0.3975)
    std = (0.2770, 0.2691, 0.2821)
    transform = transforms.Compose([
        transforms.Resize(32),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    dst_train = tv_datasets.ImageFolder(root=str(train_root), transform=transform)
    dst_train.targets = torch.tensor(dst_train.targets, dtype=torch.long)
    dst_test = TinyImageNetValidation(str(root), transform=transform)
    return channel, im_size, num_classes, dst_train.classes, mean, std, dst_train, dst_test


def _load_cifar(dataset_cls, data_path: str, num_classes: int, mean, std):
    channel = 3
    im_size = (32, 32)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    dst_train = dataset_cls(data_path, train=True, download=True, transform=transform)
    dst_test = dataset_cls(data_path, train=False, download=True, transform=transform)
    dst_train.targets = torch.tensor(dst_train.targets, dtype=torch.long)
    dst_test.targets = torch.tensor(dst_test.targets, dtype=torch.long)
    return channel, im_size, num_classes, dst_train.classes, mean, std, dst_train, dst_test


def _load_cifar10(data_path: str):
    return _load_cifar(
        tv_datasets.CIFAR10, data_path, 10,
        mean=(0.4914, 0.4822, 0.4465), std=(0.2470, 0.2435, 0.2616),
    )


def _load_cifar10_dm_official(data_path: str):
    return _load_cifar(
        tv_datasets.CIFAR10, data_path, 10,
        mean=(0.4914, 0.4822, 0.4465), std=(0.2023, 0.1994, 0.2010),
    )


def _load_cifar100(data_path: str):
    return _load_cifar(
        tv_datasets.CIFAR100, data_path, 100,
        mean=(0.5071, 0.4865, 0.4407), std=(0.2673, 0.2564, 0.2762),
    )


def _load_svhn(data_path: str):
    channel = 3
    im_size = (32, 32)
    num_classes = 10
    mean = (0.4377, 0.4438, 0.4728)
    std = (0.1980, 0.2010, 0.1970)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    dst_train = tv_datasets.SVHN(data_path, split="train", download=True, transform=transform)
    dst_test = tv_datasets.SVHN(data_path, split="test", download=True, transform=transform)
    class_names = [str(c) for c in range(num_classes)]
    dst_train.classes = list(class_names)
    dst_test.classes = list(class_names)
    dst_train.targets = torch.tensor(dst_train.labels, dtype=torch.long)
    dst_test.targets = torch.tensor(dst_test.labels, dtype=torch.long)
    return channel, im_size, num_classes, class_names, mean, std, dst_train, dst_test


def _load_mnist(data_path: str):
    channel = 1
    im_size = (28, 28)
    num_classes = 10
    mean = (0.1307,)
    std = (0.3081,)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    dst_train = tv_datasets.MNIST(data_path, train=True, download=True, transform=transform)
    dst_test = tv_datasets.MNIST(data_path, train=False, download=True, transform=transform)
    class_names = [str(c) for c in range(num_classes)]
    return channel, im_size, num_classes, class_names, mean, std, dst_train, dst_test


_LOADERS = {
    "CIFAR10": _load_cifar10,
    "CIFAR100": _load_cifar100,
    "SVHN": _load_svhn,
    "MNIST": _load_mnist,
    "TinyImageNet": _load_tiny_imagenet,
}


def load_dataset(name: str, data_path: str | None = None, normalization: str | None = None):
    """Load one real dataset."""
    name = normalize_name(name)
    if name == "CIFAR10" and normalization in {"dm_official", "official_dm"}:
        resolved = resolve_data_path(name, data_path)
        return _load_cifar10_dm_official(resolved)
    if name not in _LOADERS:
        raise ValueError(f"不支持的数据集：{name}（可选：{sorted(_LOADERS)}）")
    resolved = resolve_data_path(name, data_path)
    return _LOADERS[name](resolved)


def dataset_info(name: str, channel: int, im_size, num_classes: int, class_names, mean=None, std=None) -> dict:
    info = {
        "dataset": name,
        "channel": channel,
        "im_size": list(im_size),
        "num_classes": num_classes,
        "class_names": list(class_names),
    }
    if mean is not None and std is not None:
        info["mean"] = [float(v) for v in mean]
        info["std"] = [float(v) for v in std]
    return info
