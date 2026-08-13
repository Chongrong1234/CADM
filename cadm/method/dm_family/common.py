"""DM 家族共享基建：随机网络采样、按类真实批次、S 初始化、embedding 提取。

DM 家族（dm / cafe / idm / iid / datadam / m3d / dance / dsdm / ncfm / wmdd / optical …）
的共同结构：每步用一个（或一组）网络取 embedding，在该空间里构造分布匹配损失，
Adam 更新合成数据 S。差异只在"用什么网络"与"损失怎么构造"，公共零件收在这里。
"""

from typing import Dict, Optional, Tuple

import torch
from torch import nn

from model.embedder_pool import EmbedderPool
from model.nets import get_net

# 统一用 EmbedderPool.forward_embed（embedding_recorder 机制，保留输入梯度通路）
forward_embed = EmbedderPool.forward_embed


def fresh_net(name: str, channel: int, num_classes: int, im_size, device: str) -> nn.Module:
    """构造一个随机初始化、参数冻结但保留输入梯度通路的网络（DM 每步采样用）。"""
    net = get_net(name, channel, num_classes, im_size)
    net.requires_grad_(False)   # 参数不参与优化
    net.eval()                  # BN/Dropout 固定
    return net.to(device)


def real_batch_per_class(dst_train, num_classes: int, batch_size: int,
                         generator: Optional[torch.Generator] = None) -> Dict[int, torch.Tensor]:
    """每类采样 batch_size 张真实图（不足有放回），返回 {c: images[bs,C,H,W]}。"""
    targets = torch.as_tensor(dst_train.targets)
    out: Dict[int, torch.Tensor] = {}
    for c in range(num_classes):
        idx = torch.nonzero(targets == c).flatten()
        if len(idx) == 0:
            raise ValueError(f"类别 {c} 在训练集中没有样本")
        pick = idx[torch.randint(len(idx), (batch_size,), generator=generator)]
        out[c] = torch.stack([dst_train[int(i)][0] for i in pick])
    return out


def init_syn_from_real(dst_train, num_classes: int, ipc: int, channel: int, im_size,
                       generator: Optional[torch.Generator] = None
                       ) -> Tuple[torch.Tensor, torch.Tensor]:
    """按类采 IPC 张真实图初始化 S（归一化像素空间），返回 (images, labels)。"""
    targets = torch.as_tensor(dst_train.targets)
    labels = torch.arange(num_classes).repeat_interleave(ipc)
    images = torch.empty(num_classes * ipc, channel, *im_size)
    for c in range(num_classes):
        idx = torch.nonzero(targets == c).flatten()
        if len(idx) == 0:
            raise ValueError(f"类别 {c} 在训练集中没有样本，无法初始化 S")
        if len(idx) >= ipc:
            chosen = idx[torch.randperm(len(idx), generator=generator)[:ipc]]
        else:
            chosen = idx[torch.randint(len(idx), (ipc,), generator=generator)]
        for j, i in enumerate(chosen):
            images[c * ipc + j] = dst_train[int(i)][0]
    return images, labels
