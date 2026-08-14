"""Coreset 基线适配器：把本地 method.coreset 的 Uniform/Herding/kCenterGreedy 封装为 BaseSelector。

注册名：random / herding / kcenter。产物为标准 indices artifact。
fraction 由配置换算：fraction = ipc × num_classes / len(dst_train)。
CoresetMethod 需要 dst_train.targets（可比较数组）与 dst_train.classes，这里统一适配。
（coreset 实现移植自 DeepCore 项目、本地维护，见 method/coreset/。）
"""

from types import SimpleNamespace
from typing import Any, Dict

import numpy as np
from registry import register_method

from .base import BaseSelector


def _coreset_class(name: str):
    """延迟导入本地 coreset 方法，避免 method 枚举时加载训练依赖。"""
    from .coreset import Herding, Uniform, kCenterGreedy

    classes = {
        "Uniform": Uniform,
        "Herding": Herding,
        "kCenterGreedy": kCenterGreedy,
    }
    return classes[name]


def _prepare_dst_train(dst_train):
    """Coreset 方法要求 .targets 支持 `== c` 逐元素比较、.classes 存在。"""
    if not hasattr(dst_train, "classes"):
        dst_train.classes = list(range(int(np.max(dst_train.targets)) + 1))
    if not isinstance(dst_train.targets, np.ndarray):
        dst_train.targets = np.asarray(list(dst_train.targets))
    return dst_train


def _coreset_args(cfg: Dict[str, Any], device: str) -> SimpleNamespace:
    """把框架配置翻译成 coreset 方法所需的 args 命名空间。"""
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


class _CoresetSelector(BaseSelector):
    """公共骨架：fraction 换算 + args 适配 + select() 调用。子类给出 coreset_cls_name。"""

    coreset_cls_name = ""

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
        method = _coreset_class(self.coreset_cls_name)(
            _prepare_dst_train(self.dst_train), _coreset_args(cfg, self.device),
            fraction=fraction, random_seed=int(cfg.get("seed", 0)),
            balance=bool(cfg.get("balance", False)), **self.extra_kwargs())
        result = method.select()
        indices = np.asarray(result["indices"], dtype=np.int64)
        return {"indices": indices,
                "info": {"coreset_size": int(indices.size), "fraction": fraction}}


@register_method("random", "selector")
class RandomSelector(_CoresetSelector):
    """均匀随机抽样（本地移植的 Uniform）。"""

    coreset_cls_name = "Uniform"

    def extra_kwargs(self):
        return {"replace": bool(self.cfg.get("replace", False))}


@register_method("herding", "selector")
class HerdingSelector(_CoresetSelector):
    """Herding（贪心类均值逼近，本地移植）；embedding 网络见 cfg['model']。"""

    coreset_cls_name = "Herding"

    def extra_kwargs(self):
        return {"epochs": int(self.cfg["selection"]["epochs"]),
                "specific_model": self.cfg["model"]}


@register_method("kcenter", "selector")
class KCenterSelector(_CoresetSelector):
    """K-Center Greedy 覆盖（本地移植的 kCenterGreedy）。"""

    coreset_cls_name = "kCenterGreedy"

    def extra_kwargs(self):
        return {"epochs": int(self.cfg["selection"]["epochs"]),
                "specific_model": self.cfg["model"],
                "torchvision_pretrain": False}
