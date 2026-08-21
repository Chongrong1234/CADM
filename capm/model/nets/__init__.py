"""Network registry：全部架构均为本包本地实现（部分移植自 DeepCore，现本地维护）。"""

from .alexnet import AlexNet
from .convnet import ConvNet3, ConvNet3BN, ConvNet3IN
from .lenet import LeNet
from .mixer import MLPMixerS
from .mlp import MLP
from .mobilenetv2 import MobileNetV2
from .resnet import ResNet18, ResNet34, ResNet50, ResNet101, ResNet152
from .vgg import VGG11, VGG13, VGG16, VGG19
from .vit import ViTTiny

_REGISTRY = {
    "ConvNet3": ConvNet3,
    "ConvNet3IN": ConvNet3IN,
    "ConvNet3BN": ConvNet3BN,
    "ConvNet": ConvNet3IN,
    "ConvNetIN": ConvNet3IN,
    "ConvNetBN": ConvNet3BN,
    "ConvNetOfficial": ConvNet3IN,
    "ConvNet_GBN": ConvNet3IN,
    "ViTTiny": ViTTiny,
    "MLPMixerS": MLPMixerS,
    "MobileNetV2": MobileNetV2,
    "MLP": MLP,
    "LeNet": LeNet,
    "AlexNet": AlexNet,
    "VGG11": VGG11,
    "VGG13": VGG13,
    "VGG16": VGG16,
    "VGG19": VGG19,
    "ResNet18": ResNet18,
    "ResNet34": ResNet34,
    "ResNet50": ResNet50,
    "ResNet101": ResNet101,
    "ResNet152": ResNet152,
}


def get_net(name: str, channel: int, num_classes: int, im_size, **kwargs):
    """Construct one registered network."""
    if name not in _REGISTRY:
        raise KeyError(f"Unknown network '{name}'. Available: {sorted(_REGISTRY)}")
    return _REGISTRY[name](channel, num_classes, im_size, **kwargs)


__all__ = ["ConvNet3", "ConvNet3IN", "ConvNet3BN", "ViTTiny", "MLPMixerS", "MobileNetV2", "MLP", "LeNet", "AlexNet",
           "VGG11", "VGG13", "VGG16", "VGG19",
           "ResNet18", "ResNet34", "ResNet50", "ResNet101", "ResNet152",
           "get_net"]
