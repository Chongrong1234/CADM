"""CAPM 蒸馏入口。

用法：
    python scripts/run_capm.py --config method/capm_cifar10_ipc10.yaml [--run-name xxx]
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from method.capm import CAPMDistiller, build_embedder_pool
from utils.config import load_recipe_config
from utils.capm_targets import precompute_targets
from utils.seed import set_seeds
from dataset import load_dataset


def parse_args():
    p = argparse.ArgumentParser(description="CAPM 跨架构原型匹配蒸馏")
    p.add_argument("--config", required=True,
                   help="配方路径，如 method/capm_cifar10_ipc10.yaml")
    p.add_argument("--run-name", default=None, help="存档子目录名，默认 {dataset}_ipc{ipc}")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_recipe_config(args.config)
    set_seeds(int(cfg.get("seed", 0)))
    device = args.device
    channel, im_size, num_classes, class_names, mean, std, dst_train, dst_test = \
        load_dataset(cfg["dataset"], cfg["data_path"])

    pool = build_embedder_pool(cfg, channel, num_classes, im_size, device)

    # Targets are tied to the frozen pool and reused only when its cache key matches.
    targets = precompute_targets(
        pool,
        dst_train,
        num_classes,
        int(cfg["ipc"]),
        int(cfg["precompute"]["batch_size"]),
        int(cfg["precompute"]["kmeans_iterations"]),
        int(cfg["seed"]),
        cfg["precompute"]["cache_path"].format(dataset=cfg["dataset"]),
        cfg["dataset"],
    )
    distiller = CAPMDistiller(
        cfg,
        pool,
        targets,
        dst_train,
        channel,
        num_classes,
        im_size,
        device,
    )
    run_name = args.run_name or f"{cfg['dataset']}_ipc{cfg['ipc']}"
    save_dir = os.path.join(cfg["paths"]["checkpoint_dir"], "distill", run_name)
    distiller.run(save_dir)
if __name__ == "__main__":
    main()
