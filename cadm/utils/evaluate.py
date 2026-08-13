"""合成数据评测：在 S 上按 DeepCore SGD 配方训练给定架构，在真实测试集测 top1。

训练/测试循环复用 DeepCore 顶层 utils.py（train/test/init_recorder），
配方与 DeepCore main.py 一致：SGD(lr, momentum=0.9, wd=5e-4, nesterov)
+ CosineAnnealingLR(T_max=len(train_loader)*epochs, eta_min=min_lr)，per-batch step。
"""

import json
import os
import sys
from types import SimpleNamespace
from typing import Dict, Mapping, Optional, Sequence

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model.nets import get_net

_DEEPCORE_DEFAULT = "/root/DeepCore"


def _deepcore_utils(deepcore_path: Optional[str] = None):
    """导入 DeepCore 顶层 utils.py 的 train/test/init_recorder（只读复用，不修改 DeepCore）。"""
    path = deepcore_path or _DEEPCORE_DEFAULT
    if path not in sys.path:
        sys.path.insert(0, path)
    from utils import init_recorder, test, train  # noqa: E402  DeepCore 顶层模块
    return train, test, init_recorder


def train_net(net: nn.Module, train_set, test_set, *, epochs: int, batch_size: int,
              lr: float, momentum: float, weight_decay: float, nesterov: bool, min_lr: float,
              device: str, print_freq: int = 50, num_workers: int = 2,
              snapshot_epochs: Optional[Mapping[int, str]] = None,
              snapshot_dir: Optional[str] = None,
              snapshot_meta: Optional[dict] = None,
              deepcore_path: Optional[str] = None) -> float:
    """按 DeepCore 配方训练 net 并在 test_set 上测 top1。

    snapshot_epochs 形如 {epoch: stage}：这些 epoch 结束时存
    {state_dict, arch, stage, epoch, acc} 到 {snapshot_dir}/{arch}_{stage}.pt
    （snapshot_meta 必须含 "arch"）。返回末 epoch 的 test top1。
    """
    train, test, init_recorder = _deepcore_utils(deepcore_path)
    loader_tr = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                           num_workers=num_workers, drop_last=False)
    loader_te = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                           num_workers=num_workers, drop_last=False)
    net.to(device)
    criterion = nn.CrossEntropyLoss(reduction="none").to(device)  # utils.train/test 内部 .mean()
    optimizer = torch.optim.SGD(net.parameters(), lr, momentum=momentum,
                                weight_decay=weight_decay, nesterov=nesterov)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=len(loader_tr) * epochs, eta_min=min_lr)
    args = SimpleNamespace(device=device, print_freq=print_freq)
    rec = init_recorder()
    if snapshot_epochs and snapshot_dir is not None:
        os.makedirs(snapshot_dir, exist_ok=True)

    acc = 0.0
    for epoch in range(1, epochs + 1):
        train(loader_tr, net, criterion, optimizer, scheduler, epoch, args, rec)
        acc = float(test(loader_te, net, criterion, epoch, args, rec))
        if snapshot_epochs and epoch in snapshot_epochs:
            stage = snapshot_epochs[epoch]
            meta = dict(snapshot_meta or {})
            filename = f"{meta['arch']}_{stage}.pt"
            torch.save({**meta, "stage": stage, "state_dict": net.state_dict(),
                        "epoch": epoch, "acc": acc},
                       os.path.join(snapshot_dir, filename))
            print(f"[snapshot] epoch {epoch} → {filename} (acc {acc:.2f})")
    return acc


def evaluate_syn(syn_path: str, archs: Sequence[str], test_set, *, channel: int, num_classes: int,
                 im_size, epochs: int, batch_size: int, lr: float, momentum: float,
                 weight_decay: float, nesterov: bool, min_lr: float, device: str,
                 print_freq: int = 50, num_workers: int = 2, seed: int = 0,
                 json_path: Optional[str] = None,
                 deepcore_path: Optional[str] = None) -> Dict[str, float]:
    """加载合成 .pt → TensorDataset，逐架构训练并在真实测试集测 top1，返回 {arch: acc}。"""
    data = torch.load(syn_path, map_location="cpu", weights_only=True)
    images, labels = data["images"], data["labels"]
    print(f"[evaluate] 合成数据：{syn_path}，{images.shape[0]} 张（迭代 {data.get('iteration')}）")
    train_set = TensorDataset(images, labels)

    accs: Dict[str, float] = {}
    for arch in archs:
        torch.manual_seed(seed)
        net = get_net(arch, channel, num_classes, im_size)
        acc = train_net(net, train_set, test_set, epochs=epochs, batch_size=batch_size,
                        lr=lr, momentum=momentum, weight_decay=weight_decay, nesterov=nesterov,
                        min_lr=min_lr, device=device, print_freq=print_freq,
                        num_workers=num_workers, deepcore_path=deepcore_path)
        accs[arch] = acc
        print(f"[evaluate] {arch}: test top1 = {acc:.2f}")

    print("[evaluate] 汇总：" + json.dumps(accs, indent=1))
    if json_path:
        os.makedirs(os.path.dirname(os.path.abspath(json_path)), exist_ok=True)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({"syn": syn_path, "accs": accs}, f, ensure_ascii=False, indent=1)
        print(f"[evaluate] 已写 {json_path}")
    return accs
