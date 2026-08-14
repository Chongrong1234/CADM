"""本地移植 coreset 方法（method.coreset）的冒烟测试。

20 样本、2 类、3x32x32 的合成 TensorDataset，CPU 上直接实例化
Uniform / Herding / kCenterGreedy，校验预算与确定性。
"""

from types import SimpleNamespace

import numpy as np
import torch

from method.coreset import Herding, Uniform, kCenterGreedy

N_TRAIN = 20
NUM_CLASSES = 2
FRACTION = 0.2
BUDGET = round(N_TRAIN * FRACTION)  # 4


def _make_dst_train():
    torch.manual_seed(0)
    images = torch.randn(N_TRAIN, 3, 32, 32)
    labels = torch.arange(N_TRAIN) % NUM_CLASSES
    dst_train = torch.utils.data.TensorDataset(images, labels)
    dst_train.targets = labels.numpy()
    dst_train.classes = list(range(NUM_CLASSES))
    return dst_train


def _make_args():
    """字段与 method/coreset_baselines._coreset_args 一致。"""
    return SimpleNamespace(
        device="cpu",
        gpu=None,
        workers=0,
        print_freq=10,
        num_classes=NUM_CLASSES,
        channel=3,
        im_size=(32, 32),
        model="MLP",
        selection_batch=8,
        selection_optimizer="SGD",
        selection_lr=0.01,
        selection_momentum=0.9,
        selection_weight_decay=5e-4,
        selection_nesterov=False,
        selection_test_interval=0,
        selection_test_fraction=0.0,
    )


def test_uniform_budget_and_determinism():
    dst_train = _make_dst_train()
    first = Uniform(dst_train, _make_args(), fraction=FRACTION, random_seed=0).select()["indices"]
    second = Uniform(dst_train, _make_args(), fraction=FRACTION, random_seed=0).select()["indices"]
    assert len(first) == BUDGET
    assert np.array_equal(first, second)


def test_herding_balance_budget():
    method = Herding(_make_dst_train(), _make_args(), fraction=FRACTION, random_seed=0,
                     epochs=1, specific_model="MLP", balance=True)
    indices = method.select()["indices"]
    assert len(indices) == BUDGET


def test_kcenter_balance_budget():
    method = kCenterGreedy(_make_dst_train(), _make_args(), fraction=FRACTION, random_seed=0,
                           epochs=0, specific_model="MLP", torchvision_pretrain=False, balance=True)
    indices = method.select()["indices"]
    assert len(indices) == BUDGET
