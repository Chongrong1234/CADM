"""MobileNetV2 的 32×32 适配版：torchvision 骨干，首 conv stride 2→1，分类头换 num_classes。

外包一层提供与 deepcore.nets 等价的 embedding_recorder / get_last_layer / no_grad 接口；
features 输出经 adaptive avgpool → flatten 作为 embedding。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import set_grad_enabled
from torchvision.models import mobilenet_v2

from deepcore.nets.nets_utils import EmbeddingRecorder


class MobileNetV2(nn.Module):
    """torchvision.models.mobilenet_v2(weights=None) 的 CIFAR 适配封装。"""

    def __init__(self, channel: int, num_classes: int, im_size, record_embedding: bool = False,
                 no_grad: bool = False, pretrained: bool = False):
        if pretrained:
            raise NotImplementedError("torchvision pretrained models not available.")
        super().__init__()
        net = mobilenet_v2(weights=None)
        if channel != 3:
            out_ch = net.features[0][0].out_channels
            net.features[0][0] = nn.Conv2d(channel, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        net.features[0][0].stride = (1, 1)  # 32×32 小图：去掉首层下采样
        in_features = net.classifier[-1].in_features
        net.classifier[-1] = nn.Linear(in_features, num_classes)
        self.features = net.features
        self.classifier = net.classifier

        self.embedding_recorder = EmbeddingRecorder(record_embedding)
        self.no_grad = no_grad

    def get_last_layer(self):
        return self.classifier[-1]

    def forward(self, x):
        with set_grad_enabled(not self.no_grad):
            out = self.features(x)
            out = F.adaptive_avg_pool2d(out, 1).flatten(1)
            out = self.embedding_recorder(out)
            out = self.classifier(out)
        return out
