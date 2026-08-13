"""MLP-Mixer-S/32 的 32×32 适配版：patch=4（64 tokens），dim=128，4 个 mixer block。

token 维全局平均池化作为 embedding，接口与 deepcore.nets 模板一致。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import set_grad_enabled

from deepcore.nets.nets_utils import EmbeddingRecorder


class _MixerBlock(nn.Module):
    """标准 Mixer block：token-mixing MLP + channel-mixing MLP，各带 LayerNorm 与残差。"""

    def __init__(self, num_tokens: int, dim: int, tokens_mlp_dim: int, channels_mlp_dim: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.token_fc1 = nn.Linear(num_tokens, tokens_mlp_dim)
        self.token_fc2 = nn.Linear(tokens_mlp_dim, num_tokens)
        self.norm2 = nn.LayerNorm(dim)
        self.channel_fc1 = nn.Linear(dim, channels_mlp_dim)
        self.channel_fc2 = nn.Linear(channels_mlp_dim, dim)

    def forward(self, x):  # x: [B, tokens, dim]
        y = self.norm1(x).transpose(1, 2)                  # [B, dim, tokens]
        y = self.token_fc2(F.gelu(self.token_fc1(y)))
        x = x + y.transpose(1, 2)
        y = self.norm2(x)
        y = self.channel_fc2(F.gelu(self.channel_fc1(y)))
        return x + y


class MLPMixerS(nn.Module):
    """patch=4, dim=128, depth=4 的小型 MLP-Mixer。"""

    PATCH: int = 4
    DIM: int = 128
    DEPTH: int = 4
    TOKENS_MLP_DIM: int = 64
    CHANNELS_MLP_DIM: int = 256

    def __init__(self, channel: int, num_classes: int, im_size, record_embedding: bool = False,
                 no_grad: bool = False, pretrained: bool = False):
        if pretrained:
            raise NotImplementedError("torchvision pretrained models not available.")
        super().__init__()
        h, w = im_size
        if h % self.PATCH != 0 or w % self.PATCH != 0:
            raise ValueError(f"im_size {im_size} 必须能被 patch={self.PATCH} 整除")
        n_tokens = (h // self.PATCH) * (w // self.PATCH)

        self.patch_embed = nn.Conv2d(channel, self.DIM, kernel_size=self.PATCH, stride=self.PATCH)
        self.blocks = nn.Sequential(*[
            _MixerBlock(n_tokens, self.DIM, self.TOKENS_MLP_DIM, self.CHANNELS_MLP_DIM)
            for _ in range(self.DEPTH)
        ])
        self.norm = nn.LayerNorm(self.DIM)
        self.fc = nn.Linear(self.DIM, num_classes)

        self.embedding_recorder = EmbeddingRecorder(record_embedding)
        self.no_grad = no_grad

    def get_last_layer(self):
        return self.fc

    def forward(self, x):
        with set_grad_enabled(not self.no_grad):
            out = self.patch_embed(x)                      # [B, dim, h/4, w/4]
            out = out.flatten(2).transpose(1, 2)           # [B, tokens, dim]
            out = self.blocks(out)
            out = self.norm(out).mean(dim=1)               # token 维平均池化
            out = self.embedding_recorder(out)
            out = self.fc(out)
        return out
