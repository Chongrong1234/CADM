from typing import Any

from .nets import ConvNet3, MLPMixerS, MobileNetV2, ViTTiny, get_net
from registry import MODEL


class ModelBuilder:
    """ImageBindDC-style network builder used by the shared MODEL registry."""

    def __init__(self, name: str = "ConvNet3", channel: int = 3,
                 num_classes: int = 10, im_size=(32, 32), **kwargs):
        self.name = name
        self.channel = channel
        self.num_classes = num_classes
        self.im_size = im_size
        self.kwargs = kwargs

    def build(self):
        return get_net(self.name, self.channel, self.num_classes, self.im_size, **self.kwargs)


@MODEL.register("convnet3")
class ConvNet3Builder(ModelBuilder):
    def __init__(self, **kwargs):
        super().__init__(name="ConvNet3", **kwargs)


@MODEL.register("mlp")
class MLPBuilder(ModelBuilder):
    def __init__(self, **kwargs):
        super().__init__(name="MLP", **kwargs)


@MODEL.register("default")
def default_model(name: str, channel: int, num_classes: int, im_size, **kwargs: Any):
    return get_net(name, channel, num_classes, im_size, **kwargs)


def get_model(name: str, channel: int, num_classes: int, im_size, **kwargs: Any):
    """Create a network directly, falling back to the DeepCore network catalog."""
    if MODEL.has(name) and name.strip().lower() != "default":
        builder = MODEL.get(name)(channel=channel, num_classes=num_classes,
                                  im_size=im_size, **kwargs)
        return builder.build()
    return get_net(name, channel, num_classes, im_size, **kwargs)


def list_models():
    return sorted(set(MODEL.registry) | {"convnet3", "vittiny", "mlpmixers", "mobilenetv2"})


__all__ = [
    "ConvNet3",
    "MLPMixerS",
    "MLPBuilder",
    "MobileNetV2",
    "ConvNet3Builder",
    "ModelBuilder",
    "ViTTiny",
    "get_model",
    "list_models",
]
