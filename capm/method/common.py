"""Shared real-data batch, initialization, and pixel-clamp helpers."""

from typing import Dict, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from model.embedder_pool import EmbedderPool
from model.nets import get_net

# 统一用 EmbedderPool.forward_embed（embedding_recorder 机制，保留输入梯度通路）
forward_embed = EmbedderPool.forward_embed

_REAL_CLASS_TENSOR_CACHE: Dict[tuple[int, str, int], list[torch.Tensor]] = {}
_FULL_TENSOR_CACHE: Dict[tuple[int, str], torch.Tensor] = {}


def fresh_net(name: str, channel: int, num_classes: int, im_size, device: str) -> nn.Module:
    """构造一个随机初始化、参数冻结但保留输入梯度通路的网络（DM 每步采样用）。"""
    net = get_net(name, channel, num_classes, im_size)
    net.requires_grad_(False)   # 参数不参与优化
    net.eval()                  # BN/Dropout 固定
    return net.to(device)


def full_train_tensor(dst_train, device=None) -> torch.Tensor:
    """缓存整个变换后训练集 [N,C,H,W]（数据集顺序），避免逐张 __getitem__。

    张量值与 ``torch.stack([dst_train[i][0] for i in range(N)])`` 位级一致
    （见 dataset.extract_all_images）。按 (数据集, 设备) 缓存，进程内共享。
    """
    cache_device = str(torch.device(device)) if device is not None else "cpu"
    key = (id(dst_train), cache_device)
    cached = _FULL_TENSOR_CACHE.get(key)
    if cached is not None:
        return cached

    from dataset import extract_all_images

    images = extract_all_images(dst_train)
    if device is not None:
        images = images.to(device, non_blocking=True)
    _FULL_TENSOR_CACHE[key] = images
    return images


def class_tensor_cache(dst_train, num_classes: int, device=None) -> list[torch.Tensor]:
    cache_device = str(torch.device(device)) if device is not None else "cpu"
    key = (id(dst_train), cache_device, num_classes)
    cached = _REAL_CLASS_TENSOR_CACHE.get(key)
    if cached is not None:
        return cached

    full = full_train_tensor(dst_train)
    targets = torch.as_tensor(dst_train.targets)
    class_tensors: list[torch.Tensor] = []
    for c in range(num_classes):
        idx = torch.nonzero(targets == c).flatten()
        if len(idx) == 0:
            raise ValueError(f"类别 {c} 在训练集中没有样本")
        images = full.index_select(0, idx)
        if device is not None:
            images = images.to(device, non_blocking=True)
        class_tensors.append(images)
    _REAL_CLASS_TENSOR_CACHE[key] = class_tensors
    return class_tensors


def real_batch_per_class(
    dst_train,
    num_classes: int,
    batch_size: int,
    generator: Optional[torch.Generator] = None,
    device=None,
    use_cache: bool = True,
    replacement: bool = True,
) -> Dict[int, torch.Tensor]:
    """每类采样 ``batch_size`` 张真实图。

    ``replacement=False`` 对应官方 DM ``permutation(... )[:n]`` 的无放回
    采样；样本不足时直接失败，不静默改变 batch 大小或采样分布。
    其他方法的历史语义默认保持有放回。
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    def sample_indices(count: int) -> torch.Tensor:
        if replacement:
            return torch.randint(count, (batch_size,), generator=generator)
        if batch_size > count:
            raise ValueError(
                "without-replacement sampling requires batch_size <= class size: "
                f"batch_size={batch_size}, class_size={count}"
            )
        return torch.randperm(count, generator=generator)[:batch_size]

    if use_cache:
        class_tensors = class_tensor_cache(dst_train, num_classes, device=device)
        out: Dict[int, torch.Tensor] = {}
        for c, images in enumerate(class_tensors):
            pick = sample_indices(images.shape[0])
            if images.device.type != "cpu":
                pick = pick.to(images.device, non_blocking=True)
            out[c] = images.index_select(0, pick)
        return out

    targets = torch.as_tensor(dst_train.targets)
    out: Dict[int, torch.Tensor] = {}
    for c in range(num_classes):
        idx = torch.nonzero(targets == c).flatten()
        if len(idx) == 0:
            raise ValueError(f"类别 {c} 在训练集中没有样本")
        pick = idx[sample_indices(len(idx))]
        out[c] = torch.stack([dst_train[int(i)][0] for i in pick])
    return out


def init_syn_from_real(dst_train, num_classes: int, ipc: int, channel: int, im_size,
                       generator: Optional[torch.Generator] = None,
                       init: str = "real",
                       factor: int = 1,
                       ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Initialize synthetic images in normalized pixel space."""
    if init not in {"real", "random", "noise", "mix"}:
        raise ValueError(f"unsupported synthetic initialization: {init}")
    targets = torch.as_tensor(dst_train.targets)
    labels = torch.arange(num_classes).repeat_interleave(ipc)
    if init == "noise":
        return torch.randn(
            num_classes * ipc,
            channel,
            *im_size,
            generator=generator,
        ), labels

    images = torch.empty(num_classes * ipc, channel, *im_size)
    if init == "mix":
        factor = int(factor)
        if factor <= 0:
            raise ValueError("mix initialization requires factor > 0")
        height, width = im_size
        h_base, h_rem = divmod(height, factor)
        w_base, w_rem = divmod(width, factor)
        for c in range(num_classes):
            idx = torch.nonzero(targets == c).flatten()
            if len(idx) == 0:
                raise ValueError(f"类别 {c} 在训练集中没有样本，无法初始化 S")
            count = ipc * factor * factor
            if len(idx) >= count:
                chosen = idx[torch.randperm(len(idx), generator=generator)[:count]]
            else:
                chosen = idx[torch.randint(len(idx), (count,), generator=generator)]
            source = torch.stack([dst_train[int(i)][0] for i in chosen])
            k = 0
            h_loc = 0
            for row in range(factor):
                h_size = h_base + (1 if row < h_rem else 0)
                w_loc = 0
                for col in range(factor):
                    w_size = w_base + (1 if col < w_rem else 0)
                    patch = F.interpolate(
                        source[k * ipc:(k + 1) * ipc],
                        size=(h_size, w_size),
                        mode="bilinear",
                        align_corners=False,
                    )
                    images[c * ipc:(c + 1) * ipc, :, h_loc:h_loc + h_size,
                           w_loc:w_loc + w_size] = patch
                    w_loc += w_size
                    k += 1
                h_loc += h_size
        return images, labels

    # Preserve class labels when choosing real initialization images.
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


def normalized_clamp_bounds(mean, std, device) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """合法归一化像素区间 [(0-mean)/std, (1-mean)/std]，形状 [1,C,1,1] 可广播。

    所有 image-parameterized 方法每步把合成图钳回该区间，防止梯度尖峰把像素
    推到 inf 进而 NaN（seed 44 事故）。mean/std 缺省时返回 (None, None)，
    clamp_to_valid_range 随之成为 no-op。
    """
    if mean is None or std is None:
        return None, None
    mean_t = torch.as_tensor(mean, dtype=torch.float32, device=device)
    std_t = torch.as_tensor(std, dtype=torch.float32, device=device)
    image_min = ((0.0 - mean_t) / std_t).view(1, -1, 1, 1)
    image_max = ((1.0 - mean_t) / std_t).view(1, -1, 1, 1)
    return image_min, image_max


def clamp_to_valid_range(images: torch.Tensor, image_min, image_max) -> torch.Tensor:
    """把 images 钳回 [image_min, image_max]；任一边界为 None 时原样返回。"""
    if image_min is None or image_max is None:
        return images
    return torch.maximum(torch.minimum(images, image_max), image_min)
