"""数据集加载：优先 deepcore.datasets 真实数据，失败/指定时回落内建 FakeData。

load_dataset 返回与 deepcore.datasets 函数一致的 8 元组：
    (channel, im_size, num_classes, class_names, mean, std, dst_train, dst_test)

synthetic 路径仅供无网络环境与测试使用：BalancedFakeData 标签均衡
（第 i 张标签 i % num_classes），像素归一化与 DeepCore CIFAR 一致，
带 .targets（torch.Tensor）与 .classes，满足 deepcore.methods 的要求。
"""

from pathlib import Path
from typing import List

import torch
from torchvision import datasets as tv_datasets
from torchvision import transforms
from torch.utils.data import Dataset
from PIL import Image

import deepcore.datasets as dc_datasets

from .paths import DATASET_ALIASES, LOCAL_DIR_HINTS, normalize_name, resolve_data_path

_FAKE_SPECS = {
    # dataset: (channel, im_size, num_classes, mean, std)
    "CIFAR10": (3, (32, 32), 10,
                [0.4914, 0.4822, 0.4465], [0.2470, 0.2435, 0.2616]),
    "CIFAR100": (3, (32, 32), 100,
                 [0.5071, 0.4867, 0.4408], [0.2675, 0.2565, 0.2761]),
    "SVHN": (3, (32, 32), 10,
             [0.4377, 0.4438, 0.4728], [0.1980, 0.2010, 0.1970]),
    "TinyImageNet": (3, (32, 32), 200,
                     [0.4802, 0.4481, 0.3975], [0.2770, 0.2691, 0.2821]),
    "MNIST": (1, (28, 28), 10,
              [0.1307], [0.3081]),
}

_FAKE_PER_CLASS_TRAIN = 40
_FAKE_PER_CLASS_TEST = 10


class BalancedFakeData(tv_datasets.FakeData):
    """标签均衡的 FakeData：第 i 张标签为 i % num_classes，带 DeepCore 风格 .targets/.classes。"""

    def __init__(self, size: int, image_size, num_classes: int, transform):
        super().__init__(size=size, image_size=image_size, num_classes=num_classes,
                         transform=transform)
        self.targets = torch.arange(num_classes).repeat(size // num_classes)
        self.classes: List[int] = list(range(num_classes))

    def __getitem__(self, index):
        img, _ = super().__getitem__(index)
        return img, int(self.targets[index])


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
        with open(val_root / "val_annotations.txt", encoding="utf-8") as f:
            for line in f:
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


def make_synthetic_dataset(name: str):
    """构造指定数据集形状的假数据（仅测试/无网络兜底路径）。"""
    if name not in _FAKE_SPECS:
        raise KeyError(f"内建假数据不支持 '{name}'，可选：{sorted(_FAKE_SPECS)}")
    channel, im_size, num_classes, mean, std = _FAKE_SPECS[name]
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    dst_train = BalancedFakeData(size=num_classes * _FAKE_PER_CLASS_TRAIN,
                                 image_size=(channel, *im_size),
                                 num_classes=num_classes, transform=tf)
    dst_test = BalancedFakeData(size=num_classes * _FAKE_PER_CLASS_TEST,
                                image_size=(channel, *im_size),
                                num_classes=num_classes, transform=tf)
    class_names = [str(c) for c in range(num_classes)]
    return channel, im_size, num_classes, class_names, mean, std, dst_train, dst_test


def _normalize_name(name: str) -> str:
    return normalize_name(name)


def _resolve_data_path(name: str, data_path: str) -> str:
    return resolve_data_path(name, data_path)


def _load_tiny_imagenet(data_path: str):
    root = Path(data_path)
    if not (root / "train").exists():
        root = root / "tiny-imagenet-200"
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


def load_dataset(name: str, data_path: str, synthetic: bool = False,
                 fallback_to_synthetic: bool = True):
    """加载数据集。

    ``synthetic=True`` 强制使用假数据。真实加载失败时默认回落 FakeData，
    以支持离线测试；数据准备脚本会关闭此回退，确保下载错误不会被掩盖。
    """
    name = _normalize_name(name)
    if synthetic:
        print(f"[data] --synthetic-dataset 生效：{name} 使用内建 FakeData")
        return make_synthetic_dataset(name)
    try:
        resolved = _resolve_data_path(name, data_path)
        if name == "TinyImageNet":
            return _load_tiny_imagenet(resolved)
        return dc_datasets.__dict__[name](resolved)
    except Exception as e:  # 无网络/数据缺失时兜底（仅测试路径）
        if not fallback_to_synthetic:
            raise RuntimeError(f"真实数据集 {name} 加载/下载失败: {e}") from e
        print(f"[data] 警告：真实数据集 {name} 加载失败（{type(e).__name__}: {e}），"
              f"回落内建 FakeData（仅调试用）")
        return make_synthetic_dataset(name)


def dataset_info(name: str, channel: int, im_size, num_classes: int, class_names) -> dict:
    """注入 cfg['dataset_info'] 的运行时数据集信息。"""
    return {"dataset": name, "channel": channel, "im_size": list(im_size),
            "num_classes": num_classes, "class_names": list(class_names)}
