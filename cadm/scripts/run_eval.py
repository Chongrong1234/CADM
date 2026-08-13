"""合成数据评测入口：加载 .pt → 在给定架构上按 DeepCore SGD 配方训练 → 真实测试集 top1。

用法：
    python scripts/run_eval.py --config config/recipes/cadm_cifar10_ipc10.yaml \
        --syn checkpoints/distill/CIFAR10_ipc10/syn_final.pt --archs ConvNet3 VGG11 --epochs 200
"""

import argparse
import os
import sys

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataset import load_dataset
from utils.evaluate import evaluate_syn


def parse_args():
    p = argparse.ArgumentParser(description="CADM 合成数据评测（DeepCore SGD 配方）")
    p.add_argument("--config", required=True, help="配置文件路径（提供配方与测试集）")
    p.add_argument("--syn", required=True, help="合成数据 .pt 路径（distill 产物）")
    p.add_argument("--archs", nargs="+", default=None, help="评测架构，默认 [ConvNet3]")
    p.add_argument("--epochs", type=int, default=None, help="覆盖 config 的 eval.epochs")
    p.add_argument("--device", default=None, help="默认自动选择 cuda/cpu")
    return p.parse_args()


def main():
    args = parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    channel, im_size, num_classes, class_names, mean, std, dst_train, dst_test = \
        load_dataset(cfg["dataset"], cfg["data_path"])

    ecfg = cfg["eval"]
    archs = args.archs or ["ConvNet3"]
    syn_stem = os.path.splitext(os.path.basename(args.syn))[0]
    json_path = os.path.join(cfg["paths"]["log_dir"], f"eval_{cfg['dataset']}_{syn_stem}.json")
    evaluate_syn(
        args.syn, archs, dst_test,
        channel=channel, num_classes=num_classes, im_size=im_size,
        epochs=args.epochs or int(ecfg["epochs"]), batch_size=int(ecfg["batch_size"]),
        lr=float(ecfg["lr"]), momentum=float(ecfg["momentum"]),
        weight_decay=float(ecfg["weight_decay"]), nesterov=bool(ecfg["nesterov"]),
        min_lr=float(ecfg["min_lr"]), device=device,
        print_freq=int(ecfg.get("print_freq", 50)), seed=int(cfg.get("seed", 0)),
        json_path=json_path, deepcore_path=cfg["paths"]["deepcore"])


if __name__ == "__main__":
    main()
