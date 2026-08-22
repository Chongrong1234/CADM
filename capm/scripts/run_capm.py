"""CAPM 蒸馏入口（支持 DDP；单进程统一 registry 入口见 method/capm.py 的 CAPM）。

用法：
    python scripts/run_capm.py --config config/methods/capm_cifar10_ipc10.yaml [--run-name xxx]

配置经 utils/config.load_method_config 严格合并：config/methods/capm.yaml 提供
默认全集，--config 配方只能覆盖其中已声明的键（非法键/类型不匹配直接报错）。
编排逻辑（init checkpoint / pool / targets / medoids）在 method/capm.py 的
prepare_pool_and_targets 中，与 registry 入口共用。
"""

import argparse
import os
import sys

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from method.capm import CAPMDistiller, prepare_pool_and_targets
from utils.config import load_method_config
from utils.profiling import nvtx_range, print_profiling_banner, profile_run
from utils.seed import set_seeds
from dataset import load_dataset


def parse_args():
    p = argparse.ArgumentParser(description="CAPM 跨架构原型匹配蒸馏")
    p.add_argument("--config", required=True,
                   help="配方路径，如 config/methods/capm_cifar10_ipc10.yaml")
    p.add_argument("--run-name", default=None, help="存档子目录名，默认 {dataset}_ipc{ipc}")
    p.add_argument("--seed", type=int, default=None,
                   help="覆盖配方 seed，并隔离 prototype/init cache")
    p.add_argument("--lambda-np", type=float, default=None,
                   help="覆盖配方 lambda_np，用于并行跑 CAPM loss 权重消融")
    p.add_argument("--prototype-matching", choices=("greedy", "nearest", "soft_ot", "random"),
                   default=None,
                   help="覆盖 prototype matching 模式；soft_ot 使用真实 cluster mass；"
                        "random 为随机分配质心、不做一一匹配的对照")
    p.add_argument("--prototype-ot-epsilon", type=float, default=None,
                   help="soft_ot 的熵正则系数")
    p.add_argument("--prototype-ot-iterations", type=int, default=None,
                   help="soft_ot 的 Sinkhorn 迭代次数")
    p.add_argument("--epoch-alpha", type=float, default=None,
                   help="启用 epoch power weighting：p(epoch) ∝ (epoch/max_epoch)^alpha")
    p.add_argument("--epoch-floor", type=float, default=None,
                   help="epoch weighting 的非负 floor，默认使用配方值")
    p.add_argument("--np-balance", dest="np_balance", action="store_true", default=None,
                   help="启用 NP balance，覆盖配方 np_balance.enabled")
    p.add_argument("--no-np-balance", dest="np_balance", action="store_false",
                   help="关闭 NP balance，覆盖配方 np_balance.enabled")
    p.add_argument("--device", default="cuda")
    p.add_argument("--amp", action="store_true", help="启用 CUDA AMP 混合精度")
    p.add_argument("--distributed", action="store_true",
                   help="启用 DDP；请用 torchrun --nproc_per_node=N 启动")
    p.add_argument("--ddp-backend", default=None,
                   help="DDP backend，默认 CUDA 用 nccl，CPU 用 gloo")
    p.add_argument("--local-rank", "--local_rank", type=int, default=None)
    p.add_argument("--profile", action="store_true",
                   help="开启 torch.profiler 算子级剖析（等价于 CAPM_PROFILE=1），"
                        "trace 写入蒸馏目录的 profiling/ 子目录")
    return p.parse_args()


def setup_runtime(args):
    env_world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = bool(args.distributed or env_world_size > 1)
    if distributed and env_world_size < 2:
        raise RuntimeError("--distributed 需要用 torchrun --nproc_per_node=N 启动")

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get(
        "LOCAL_RANK",
        "0" if args.local_rank is None else str(args.local_rank),
    ))

    requested = torch.device(args.device)
    if requested.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("请求 --device cuda，但当前 PyTorch 看不到 GPU")
        if distributed:
            if local_rank >= torch.cuda.device_count():
                raise RuntimeError(
                    f"LOCAL_RANK={local_rank} 超出可见 GPU 数 {torch.cuda.device_count()}"
                )
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = requested
    else:
        device = requested

    if distributed:
        backend = args.ddp_backend or ("nccl" if device.type == "cuda" else "gloo")
        dist.init_process_group(backend=backend)
        rank = dist.get_rank()
        env_world_size = dist.get_world_size()
    return device, distributed, rank, env_world_size


def main():
    args = parse_args()
    device, distributed, rank, world_size = setup_runtime(args)
    try:
        cfg = load_method_config("capm", user_config=args.config)
        if args.seed is not None:
            cfg["seed"] = int(args.seed)
        if args.lambda_np is not None:
            cfg["lambda_np"] = float(args.lambda_np)
        if args.prototype_matching is not None:
            cfg["prototype_matching"] = str(args.prototype_matching)
        if args.prototype_ot_epsilon is not None:
            cfg["prototype_ot_epsilon"] = float(args.prototype_ot_epsilon)
        if args.prototype_ot_iterations is not None:
            cfg["prototype_ot_iterations"] = int(args.prototype_ot_iterations)
        if args.epoch_alpha is not None:
            weighting = cfg.setdefault("pool", {}).setdefault("epoch_weighting", {})
            weighting["mode"] = "power"
            weighting["alpha"] = float(args.epoch_alpha)
            if args.epoch_floor is not None:
                weighting["floor"] = float(args.epoch_floor)
        if args.np_balance is not None:
            cfg.setdefault("np_balance", {})["enabled"] = bool(args.np_balance)
        set_seeds(int(cfg.get("seed", 0)))
        if rank == 0:
            print(
                f"[capm] device={device} amp={args.amp and device.type == 'cuda'} "
                f"distributed={distributed} world_size={world_size}"
            )
            if args.amp and device.type != "cuda":
                print("[capm] --amp 仅在 CUDA 上生效，当前保持 fp32")
            print_profiling_banner()
        with nvtx_range("capm.load_dataset"):
            channel, im_size, num_classes, class_names, mean, std, dst_train, dst_test = \
                load_dataset(cfg["dataset"], cfg["data_path"], normalization=cfg.get("normalization"))

        pool, targets, init_medoid_indices = prepare_pool_and_targets(
            cfg,
            dst_train,
            dst_test,
            channel=channel,
            num_classes=num_classes,
            im_size=im_size,
            device=device,
            distributed=distributed,
            rank=rank,
        )
        with nvtx_range("capm.build_distiller"):
            distiller = CAPMDistiller(
                cfg,
                pool,
                targets,
                dst_train,
                channel,
                num_classes,
                im_size,
                str(device),
                amp=args.amp,
                distributed=distributed,
                rank=rank,
                world_size=world_size,
                initialization_medoid_indices=init_medoid_indices,
                image_mean=mean,
                image_std=std,
            )
        run_name = args.run_name or f"{cfg['dataset']}_ipc{cfg['ipc']}"
        save_dir = os.path.join(cfg["paths"]["checkpoint_dir"], "distill", run_name)
        with profile_run(
            "capm_distill",
            # None lets CAPM_PROFILE=1 enable profiling (False would veto it).
            enabled=True if args.profile else None,
            out_dir=os.path.join(save_dir, "profiling"),
        ):
            with nvtx_range("capm.distiller_run", color="green"):
                distiller.run(save_dir)
    finally:
        if distributed and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
