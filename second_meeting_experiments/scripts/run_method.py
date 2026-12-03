"""Unified method runner.

config -> real dataset -> method registry -> standard artifact.

DDP：--distributed（torchrun 启动）下按 utils/distributed.py 的
batch-ensemble 语义运行——各 rank 同 seed 初始化同一份合成数据、各自采样
真实 batch，优化器 step 前跨 rank 平均梯度；产物仅 rank0 落盘。
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import method  # noqa: F401  Register all methods.
from dataset import dataset_info, load_dataset
from registry import canonical_name, get_method, method_kind
from utils.config import load_method_config
from utils.distributed import add_distributed_args, setup_distributed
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
    parser.add_argument(
        "--np-override",
        action="append",
        default=[],
        help="strict key=value override for the optional NP config",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--amp", action="store_true",
                        help="蒸馏循环启用 bf16 autocast（仅 CUDA，默认关）")
    add_distributed_args(parser)
    parser.add_argument("--profile", action="store_true",
                        help="开启 torch.profiler 算子级剖析（等价于 CAPM_PROFILE=1）")
    return parser.parse_args()


def main():
    args = parse_args()
    dist_ctx = setup_distributed(args.device, args.distributed, args.ddp_backend,
                                 args.local_rank)
    try:
        cfg = load_method_config(args.method, user_config=args.config, overrides=args.override)
        if args.amp:
            cfg["amp"] = True
        if args.np_config:
            from utils.config import load_np_config

            cfg["np"] = load_np_config(
                args.np_config,
                cfg,
                overrides=args.np_override,
            )
        if dist_ctx.enabled and canonical_name(args.method) == "capm":
            raise SystemExit(
                "capm 的 DDP 入口是 scripts/run_capm.py（registry 入口仅用于单进程调试）"
            )
        set_seeds(int(cfg.get("seed", 0)))
        device = str(dist_ctx.device)
        if dist_ctx.is_main:
            print(
                f"[run_method] method={args.method} device={device} "
                f"amp={bool(cfg.get('amp')) and dist_ctx.device.type == 'cuda'} "
                f"distributed={dist_ctx.enabled} world_size={dist_ctx.world_size}"
            )
            print_profiling_banner()

        with nvtx_range("run_method.load_dataset"):
            info = load_dataset(cfg["dataset"], cfg["data_path"], normalization=cfg.get("normalization"))
        channel, im_size, num_classes, class_names, mean, std, dst_train, dst_test = info
        cfg["dataset_info"] = dataset_info(cfg["dataset"], channel, im_size, num_classes, class_names, mean, std)
        method_cls = get_method(args.method)
        method = method_cls(cfg, dst_train, dst_test, device, dist_ctx=dist_ctx)
        profile_name = f"{args.method}_{cfg['dataset']}_ipc{cfg['ipc']}"
        with profile_run(profile_name, enabled=True if args.profile else None):
            with nvtx_range(f"{args.method}.run", color="green"):
                out_dir = method.run()
        if dist_ctx.is_main:
            print(f"[run_method] {args.method} ({method_kind(args.method)}) -> {out_dir}")
    finally:
        dist_ctx.cleanup()


if __name__ == "__main__":
    main()
