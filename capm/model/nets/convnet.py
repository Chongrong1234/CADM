"""DC/DM 风格 ConvNet-3（width=128）：conv+relu+avgpool ×3 → flatten → fc。

结构模板与本包本地模板一致（见 nets_utils.py / mlp.py / lenet.py）：
EmbeddingRecorder 插在 fc 前的 identity 位置，提供 get_last_layer() 与 no_grad 开关。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import set_grad_enabled

from .nets_utils import EmbeddingRecorder


class _ConvNet3Base(nn.Module):
    """3-layer ConvNet used by dataset-condensation baselines."""

    WIDTH: int = 128
    NORM: str | None = None

    def __init__(self, channel: int, num_classes: int, im_size, record_embedding: bool = False,
                 no_grad: bool = False, pretrained: bool = False):
        if pretrained:
            raise NotImplementedError("torchvision pretrained models not available.")
        super().__init__()
        w = self.WIDTH
        layers = []
        in_channels = channel
        for _ in range(3):
            layers.append(nn.Conv2d(in_channels, w, kernel_size=3, padding=1))
            if self.NORM == "batchnorm":
                layers.append(nn.BatchNorm2d(w, affine=True))
            elif self.NORM == "instancenorm":
                layers.append(nn.GroupNorm(w, w, affine=True))
            elif self.NORM is not None:
                raise ValueError(f"unsupported ConvNet3 norm: {self.NORM}")
            layers.extend([
                nn.ReLU(inplace=True),
                nn.AvgPool2d(kernel_size=2, stride=2),
            ])
            in_channels = w
        self.features = nn.Sequential(*layers)
        # 用 dummy 前向推算 flatten 维度，适配任意 im_size
        with torch.no_grad():
            feat_dim = self.features(torch.zeros(1, channel, *im_size)).flatten(1).shape[1]
        self.fc = nn.Linear(feat_dim, num_classes)

        self.embedding_recorder = EmbeddingRecorder(record_embedding)
        self.no_grad = no_grad

    def get_last_layer(self):
        return self.fc

    def forward(self, x):
        with set_grad_enabled(not self.no_grad):
            out = self.features(x)
            out = out.flatten(1)
            out = self.embedding_recorder(out)
            out = self.fc(out)
        return out


class ConvNet3(_ConvNet3Base):
    """3 层卷积 embedder，penultimate（fc 前 flatten）作为 embedding。"""


class ConvNet3IN(_ConvNet3Base):
    """Official DM-style ConvNet: Conv-IN-ReLU-AvgPool x3, width 128."""

    NORM = "instancenorm"


class ConvNet3BN(_ConvNet3Base):
    """DataDAM-style ConvNet: Conv-BN-ReLU-AvgPool x3, width 128."""

    NORM = "batchnorm"
