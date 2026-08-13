"""Unified method runner.

This is the thin pipeline layer inspired by ImageBindDC:
config -> dataset -> method registry -> standard artifact.
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import method  # noqa: F401  Register all methods.
from dataset import dataset_info, load_dataset
from registry import get_method, method_kind
from utils.config import load_method_config


def parse_args():
    parser = argparse.ArgumentParser(description="CADM unified method runner")
    parser.add_argument("--method", required=True, help="registered method name")
    parser.add_argument("--config", default=None, help="optional user config to merge")
    parser.add_argument("--override", action="append", default=[],
                        help="strict key=value override, may be repeated")
    parser.add_argument("--device", default=None, help="default: auto cuda/cpu")
    parser.add_argument("--synthetic-dataset", action="store_true",
                        help="force synthetic dataset for smoke/debug")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_method_config(args.method, user_config=args.config, overrides=args.override)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(int(cfg.get("seed", 0)))

    info = load_dataset(cfg["dataset"], cfg["data_path"], synthetic=args.synthetic_dataset)
    channel, im_size, num_classes, class_names, mean, std, dst_train, dst_test = info
    cfg["dataset_info"] = dataset_info(cfg["dataset"], channel, im_size, num_classes, class_names)

    method_cls = get_method(args.method)
    method = method_cls(cfg, dst_train, dst_test, device)
    out_dir = method.run()
    print(f"[run_method] {args.method} ({method_kind(args.method)}) -> {out_dir}")


if __name__ == "__main__":
    main()
