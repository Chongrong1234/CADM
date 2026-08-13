"""CADM 蒸馏入口：load data → EmbedderPool（加载 ckpt）→ precompute（缓存）→ CADMDistiller.run()。

用法：
    python scripts/run_distill.py --config config/recipes/cadm_cifar10_ipc10.yaml [--run-name xxx] [--allow-random]
"""

import argparse
import os
import sys

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from method.cadm import CADMDistiller
from model.embedder_pool import STAGES, EmbedderPool
from utils.precompute import precompute_targets
from dataset import load_dataset


def parse_args():
    p = argparse.ArgumentParser(description="CADM 跨架构分布匹配蒸馏")
    p.add_argument("--config", required=True,
                   help="配方路径，如 config/recipes/cadm_cifar10_ipc10.yaml")
    p.add_argument("--run-name", default=None, help="存档子目录名，默认 {dataset}_ipc{ipc}")
    p.add_argument("--device", default=None, help="默认自动选择 cuda/cpu")
    p.add_argument("--allow-random", action="store_true",
                       help="embedder ckpt 缺失时改用随机初始化权重（仅调试用）")
    return p.parse_args()


def main():
    args = parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    torch.manual_seed(int(cfg.get("seed", 0)))
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    channel, im_size, num_classes, class_names, mean, std, dst_train, dst_test = \
        load_dataset(cfg["dataset"], cfg["data_path"])

    # 装配池：{ckpt_dir}/{dataset}/{arch}_{stage}.pt
    ckpt_dir = os.path.join(cfg["pool"]["ckpt_dir"], cfg["dataset"])
    members = []
    for arch in cfg["pool"]["archs"]:
        ckpts = {}
        for stage in STAGES:
            path = os.path.join(ckpt_dir, f"{arch}_{stage}.pt")
            if not os.path.exists(path):
                if not args.allow_random:
                    raise FileNotFoundError(
                        f"缺少 {path}：请先运行 scripts/train_embedders.py，"
                        f"或加 --allow-random 用随机权重调试")
                print(f"[run_distill] 警告：{path} 不存在，{arch}/{stage} 使用随机权重")
                path = None
            ckpts[stage] = path
        members.append((arch, ckpts))
    pool = EmbedderPool(members, channel, num_classes, im_size, device=device)

    targets = precompute_targets(
        pool, dst_train, num_classes,
        batch_size=int(cfg["precompute"]["batch_size"]), device=device,
        cache_path=cfg["precompute"]["cache_path"].format(dataset=cfg["dataset"]),
        dataset_name=cfg["dataset"])

    distiller = CADMDistiller(cfg, pool, targets, dst_train, channel, num_classes, im_size,
                              device=device)
    run_name = args.run_name or f"{cfg['dataset']}_ipc{cfg['ipc']}"
    save_dir = os.path.join(cfg["paths"]["checkpoint_dir"], "distill", run_name)
    distiller.run(save_dir)


if __name__ == "__main__":
    main()
