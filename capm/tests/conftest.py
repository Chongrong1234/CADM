"""使 tests 可以 import 项目根下的 capm 包，并提供共享的玩具数据集构造。"""

import os
import sys

import torch
from torch.utils.data import TensorDataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def make_tiny_dataset(seed: int) -> TensorDataset:
    """8 张 3x32x32 的两类玩具数据集（每类 4 张），带 .targets 属性。"""
    generator = torch.Generator().manual_seed(seed)
    images = torch.randn(8, 3, 32, 32, generator=generator)
    labels = torch.tensor([0] * 4 + [1] * 4)
    dataset = TensorDataset(images, labels)
    dataset.targets = labels
    return dataset
