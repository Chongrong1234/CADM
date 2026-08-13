"""ViT-Tiny/32 的 32×32 适配版：patch=4（64 tokens），dim=192，depth=6，heads=3。

encoder 后 patch-token 平均池化作为 embedding，接口与 deepcore.nets 模板一致。
"""

import torch
import torch.nn as nn
from torch import set_grad_enabled

from deepcore.nets.nets_utils import EmbeddingRecorder


class ViTTiny(nn.Module):
    """patch=4, dim=192, depth=6, heads=3 的小型 Vision Transformer。"""

    PATCH: int = 4
    DIM: int = 192
    DEPTH: int = 6
    HEADS: int = 3
    MLP_RATIO: float = 4.0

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
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.DIM))
        self.pos_embed = nn.Parameter(torch.zeros(1, n_tokens + 1, self.DIM))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=self.DIM, nhead=self.HEADS, dim_feedforward=int(self.DIM * self.MLP_RATIO),
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=self.DEPTH,
                                             enable_nested_tensor=False)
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
            cls = self.cls_token.expand(out.size(0), -1, -1)
            out = torch.cat([cls, out], dim=1) + self.pos_embed
            out = self.encoder(out)
            out = out[:, 1:].mean(dim=1)                   # 输入相关的 patch-token pooled 特征
            out = self.embedding_recorder(out)
            out = self.fc(self.norm(out))
        return out
