"""Unified method runner.

config -> real dataset -> method registry -> standard artifact.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import method  # noqa: F401  Register all methods.
from dataset import dataset_info, load_dataset
from registry import get_method, method_kind
from utils.config import load_method_config
from utils.profiling import nvtx_range, print_profiling_banner, profile_run
from utils.seed import set_seeds


def parse_args():
    parser = argparse.ArgumentParser(description="Unified method runner")
    parser.add_argument("--method", required=True, help="registered method name")
    parser.add_argument("--config", default=None, help="optional user config to merge")
    parser.add_argument("--override", action="append", default=[],
                        help="strict key=value override, may be repeated")
    parser.add_argument("--np", dest="np_config", default=None,
                        help="optional NP regularizer config (config/np_*.yaml)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--amp", action="store_true",
                        help="蒸馏循环启用 bf16 autocast（仅 CUDA，默认关）")
    parser.add_argument("--profile", action="store_true",
                        help="开启 torch.profiler 算子级剖析（等价于 CAPM_PROFILE=1）")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_method_config(args.method, user_config=args.config, overrides=args.override)
    if args.amp:
        cfg["amp"] = True
    if args.np_config:
        from utils.config import load_np_config

        cfg["np"] = load_np_config(args.np_config, cfg)
    set_seeds(int(cfg.get("seed", 0)))
    device = args.device
    print_profiling_banner()

    with nvtx_range("run_method.load_dataset"):
        info = load_dataset(cfg["dataset"], cfg["data_path"], normalization=cfg.get("normalization"))
    channel, im_size, num_classes, class_names, mean, std, dst_train, dst_test = info
    cfg["dataset_info"] = dataset_info(cfg["dataset"], channel, im_size, num_classes, class_names, mean, std)
    method_cls = get_method(args.method)
    method = method_cls(cfg, dst_train, dst_test, device)
    profile_name = f"{args.method}_{cfg['dataset']}_ipc{cfg['ipc']}"
    with profile_run(profile_name, enabled=True if args.profile else None):
        with nvtx_range(f"{args.method}.run", color="green"):
            out_dir = method.run()
    print(f"[run_method] {args.method} ({method_kind(args.method)}) -> {out_dir}")


if __name__ == "__main__":
    main()
