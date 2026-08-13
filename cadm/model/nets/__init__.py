"""网络注册表：自有架构优先，未命中时回落 deepcore.nets（VGG11 / ResNet18 / MLP 等）。"""

import deepcore.nets as _deepcore_nets

from .convnet import ConvNet3
from .mixer import MLPMixerS
from .mobilenetv2 import MobileNetV2
from .vit import ViTTiny

_REGISTRY = {
    "ConvNet3": ConvNet3,
    "ViTTiny": ViTTiny,
    "MLPMixerS": MLPMixerS,
    "MobileNetV2": MobileNetV2,
}


def get_net(name: str, channel: int, num_classes: int, im_size, **kwargs):
    """按名取网：先查自有注册表，再回落 deepcore.nets.__dict__。统一 (channel, num_classes, im_size) 签名。"""
    if name in _REGISTRY:
        return _REGISTRY[name](channel, num_classes, im_size, **kwargs)
    if name in _deepcore_nets.__dict__:
        return _deepcore_nets.__dict__[name](channel, num_classes, im_size, **kwargs)
    raise KeyError(f"未知架构 '{name}'：自有注册表 {sorted(_REGISTRY)} 与 deepcore.nets 中均不存在")


__all__ = ["ConvNet3", "ViTTiny", "MLPMixerS", "MobileNetV2", "get_net"]
