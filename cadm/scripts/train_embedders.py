"""在真实 T 上训练各 embedder 架构，在训练 schedule 的 10%/50%/100% epoch 处存 early/mid/late snapshots。

用法：
    python scripts/train_embedders.py --config config/recipes/cadm_cifar10_ipc10.yaml --archs all [--epochs 200]
"""

import argparse
import os
import sys

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataset import load_dataset
from model.embedder_pool import STAGES
from model.nets import get_net
from utils.evaluate import train_net


def parse_args():
    p = argparse.ArgumentParser(description="CADM embedder 池训练（真实数据，DeepCore SGD 配方）")
    p.add_argument("--config", required=True,
                   help="配方路径，如 config/recipes/cadm_cifar10_ipc10.yaml")
    p.add_argument("--archs", nargs="+", default=["all"],
                       help="要训练的架构名单，'all' 表示 config 中 pool.archs 全部")
    p.add_argument("--epochs", type=int, default=None, help="覆盖 config 的 embedder_train.epochs")
    p.add_argument("--device", default=None, help="默认自动选择 cuda/cpu")
    return p.parse_args()


def main():
    args = parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    channel, im_size, num_classes, class_names, mean, std, dst_train, dst_test = \
        load_dataset(cfg["dataset"], cfg["data_path"])

    archs = cfg["pool"]["archs"] if args.archs == ["all"] else args.archs
    tcfg = cfg["embedder_train"]
    epochs = args.epochs or int(tcfg["epochs"])
    ratios = [float(r) for r in cfg["pool"]["stage_ratios"]]
    snapshot_epochs = {max(1, round(epochs * r)): stage for r, stage in zip(ratios, STAGES)}
    snapshot_epochs[epochs] = STAGES[-1]  # 100% 处必为 late
    ckpt_dir = os.path.join(cfg["pool"]["ckpt_dir"], cfg["dataset"])

    for arch in archs:
        torch.manual_seed(int(cfg.get("seed", 0)))
        net = get_net(arch, channel, num_classes, im_size)
        print(f"[train_embedders] {arch} @ {cfg['dataset']}: epochs={epochs}, "
              f"snapshots={ {e: s for e, s in sorted(snapshot_epochs.items())} }")
        train_net(net, dst_train, dst_test,
                  epochs=epochs, batch_size=int(tcfg["batch_size"]),
                  lr=float(tcfg["lr"]), momentum=float(tcfg["momentum"]),
                  weight_decay=float(tcfg["weight_decay"]), nesterov=bool(tcfg["nesterov"]),
                  min_lr=float(tcfg["min_lr"]), device=device,
                  print_freq=int(tcfg.get("print_freq", 100)),
                  snapshot_epochs=snapshot_epochs, snapshot_dir=ckpt_dir,
                  snapshot_meta={"arch": arch},
                  deepcore_path=cfg["paths"]["deepcore"])


if __name__ == "__main__":
    main()
