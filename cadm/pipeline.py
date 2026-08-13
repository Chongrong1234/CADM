import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import dataset  # noqa: F401  trigger DATASET registry
import loss  # noqa: F401  trigger LOSS registry
import method  # noqa: F401  trigger METHOD registry
import model  # noqa: F401  trigger MODEL registry
from factory import create_dataset, create_method
from utils import Trainer, load_cadm_cfg, read_cfg, set_seeds


def main(args):
    exp_cfg = read_cfg(args.exp_config)
    method_name = args.method or exp_cfg.get("method", "dm")
    overrides = list(exp_cfg.get("overrides", [])) + list(args.override or [])
    cfg = load_cadm_cfg(method_name, config_path=args.config, overrides=overrides)
    if args.seed is not None:
        cfg["seed"] = int(args.seed)
    set_seeds(int(cfg.get("seed", 0)))

    synthetic = bool(args.synthetic_dataset or exp_cfg.get("synthetic_dataset", False))
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    dataset_builder = create_dataset(
        cfg["dataset"],
        dataset_name=cfg["dataset"],
        data_path=cfg["data_path"],
        synthetic=synthetic,
    )
    dst_train = dataset_builder.build(mode="train")
    dst_test = dataset_builder.build(mode="test")
    cfg["dataset_info"] = dataset_builder.info

    method_obj = create_method(method_name, args=cfg, dst_train=dst_train,
                               dst_test=dst_test, device=device)
    out_dir = Trainer(method_obj).train()
    print(f"[pipeline] {method_name} -> {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_config", type=str, default="config/experiments/default.yaml")
    parser.add_argument("--method", type=str, default=None)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument("--synthetic-dataset", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    main(parser.parse_args())
