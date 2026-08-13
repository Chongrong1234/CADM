"""Coreset 基线适配器：把 deepcore.methods 的 Uniform/Herding/KCenterGreedy 封装为 BaseSelector。

注册名：random / herding / kcenter。产物为标准 indices artifact。
fraction 由配置换算：fraction = ipc × num_classes / len(dst_train)。
DeepCore 的 CoresetMethod 签名带多余 kwargs（**kwargs 兜底），且需要
dst_train.targets（可比较数组）与 dst_train.classes，这里统一适配。
"""

from types import SimpleNamespace
from typing import Any, Dict

import numpy as np
from registry import register_method

from .base import BaseSelector


def _deepcore_class(name: str):
    """延迟导入 DeepCore 方法，避免 method 枚举时加载训练依赖。"""
    from deepcore.methods import Herding, Uniform, kCenterGreedy

    classes = {
        "Uniform": Uniform,
        "Herding": Herding,
        "kCenterGreedy": kCenterGreedy,
    }
    return classes[name]


def _prepare_dst_train(dst_train):
    """DeepCore coreset 方法要求 .targets 支持 `== c` 逐元素比较、.classes 存在。"""
    if not hasattr(dst_train, "classes"):
        dst_train.classes = list(range(int(np.max(dst_train.targets)) + 1))
    if not isinstance(dst_train.targets, np.ndarray):
        dst_train.targets = np.asarray(list(dst_train.targets))
    return dst_train


def _deepcore_args(cfg: Dict[str, Any], device: str) -> SimpleNamespace:
    """把框架配置翻译成 DeepCore coreset 方法所需的 args 命名空间。"""
    info = cfg["dataset_info"]
    sel = cfg["selection"]
    return SimpleNamespace(
        device=device,
        gpu=None,
        workers=int(sel["workers"]),
        print_freq=int(sel["print_freq"]),
        num_classes=int(info["num_classes"]),
        channel=int(info["channel"]),
        im_size=tuple(info["im_size"]),
        model=cfg["model"],
        selection_batch=int(sel["batch_size"]),
        selection_optimizer=sel["optimizer"],
        selection_lr=float(sel["lr"]),
        selection_momentum=float(sel["momentum"]),
        selection_weight_decay=float(sel["weight_decay"]),
        selection_nesterov=bool(sel["nesterov"]),
        selection_test_interval=int(sel["test_interval"]),
        selection_test_fraction=float(sel["test_fraction"]),
    )


class _DeepCoreSelector(BaseSelector):
    """公共骨架：fraction 换算 + args 适配 + select() 调用。子类给出 deepcore_cls。"""

    deepcore_cls_name = ""

    def extra_kwargs(self) -> Dict[str, Any]:
        return {}

    def distill(self) -> Dict[str, Any]:
        cfg = self.cfg
        num_classes = int(cfg["dataset_info"]["num_classes"])
        n_train = len(self.dst_train)
        budget = int(cfg["ipc"]) * num_classes
        fraction = budget / n_train
        if not 0.0 < fraction <= 1.0:
            raise ValueError(f"预算越界：ipc({cfg['ipc']})×num_classes({num_classes})={budget}，"
                             f"训练集大小 {n_train}")
        method = _deepcore_class(self.deepcore_cls_name)(
            _prepare_dst_train(self.dst_train), _deepcore_args(cfg, self.device),
            fraction=fraction, random_seed=int(cfg.get("seed", 0)),
            balance=bool(cfg.get("balance", False)), **self.extra_kwargs())
        result = method.select()
        indices = np.asarray(result["indices"], dtype=np.int64)
        return {"indices": indices,
                "info": {"coreset_size": int(indices.size), "fraction": fraction}}


@register_method("random", "selector")
class RandomSelector(_DeepCoreSelector):
    """均匀随机抽样（DeepCore Uniform）。"""

    deepcore_cls_name = "Uniform"

    def extra_kwargs(self):
        return {"replace": bool(self.cfg.get("replace", False))}


@register_method("herding", "selector")
class HerdingSelector(_DeepCoreSelector):
    """Herding（贪心类均值逼近，DeepCore Herding）；embedding 网络见 cfg['model']。"""

    deepcore_cls_name = "Herding"

    def extra_kwargs(self):
        return {"epochs": int(self.cfg["selection"]["epochs"]),
                "specific_model": self.cfg["model"]}


@register_method("kcenter", "selector")
class KCenterSelector(_DeepCoreSelector):
    """K-Center Greedy 覆盖（DeepCore kCenterGreedy）。"""

    deepcore_cls_name = "kCenterGreedy"

    def extra_kwargs(self):
        return {"epochs": int(self.cfg["selection"]["epochs"]),
                "specific_model": self.cfg["model"],
                "torchvision_pretrain": False}
