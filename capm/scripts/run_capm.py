"""CAPM 蒸馏入口。

用法：
    python scripts/run_capm.py --config config/methods/capm_cifar10_ipc10.yaml [--run-name xxx]
"""

import argparse
import os
import sys

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from method.capm import CAPMDistiller, build_embedder_pool
from utils.config import load_recipe_config
from utils.capm_targets import precompute_targets
from utils.seed import set_seeds
from dataset import load_dataset


def parse_args():
    p = argparse.ArgumentParser(description="CAPM 跨架构原型匹配蒸馏")
    p.add_argument("--config", required=True,
                   help="配方路径，如 config/methods/capm_cifar10_ipc10.yaml")
    p.add_argument("--run-name", default=None, help="存档子目录名，默认 {dataset}_ipc{ipc}")
    p.add_argument("--device", default="cuda")
    p.add_argument("--amp", action="store_true", help="启用 CUDA AMP 混合精度")
    p.add_argument("--distributed", action="store_true",
                   help="启用 DDP；请用 torchrun --nproc_per_node=N 启动")
    p.add_argument("--ddp-backend", default=None,
                   help="DDP backend，默认 CUDA 用 nccl，CPU 用 gloo")
    p.add_argument("--local-rank", "--local_rank", type=int, default=None)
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


def precompute_targets_rank0_first(
    *,
    distributed: bool,
    rank: int,
    pool,
    dataset,
    num_classes: int,
    ipc: int,
    batch_size: int,
    kmeans_iterations: int,
    seed: int,
    cache_path: str,
    dataset_name: str,
):
    if not distributed:
        return precompute_targets(
            pool,
            dataset,
            num_classes,
            ipc,
            batch_size,
            kmeans_iterations,
            seed,
            cache_path,
            dataset_name,
        )

    if rank == 0:
        targets = precompute_targets(
            pool,
            dataset,
            num_classes,
            ipc,
            batch_size,
            kmeans_iterations,
            seed,
            cache_path,
            dataset_name,
        )
        dist.barrier()
    else:
        dist.barrier()
        targets = precompute_targets(
            pool,
            dataset,
            num_classes,
            ipc,
            batch_size,
            kmeans_iterations,
            seed,
            cache_path,
            dataset_name,
        )
    dist.barrier()
    return targets


def main():
    args = parse_args()
    device, distributed, rank, world_size = setup_runtime(args)
    try:
        cfg = load_recipe_config(args.config)
        set_seeds(int(cfg.get("seed", 0)))
        if rank == 0:
            print(
                f"[capm] device={device} amp={args.amp and device.type == 'cuda'} "
                f"distributed={distributed} world_size={world_size}"
            )
            if args.amp and device.type != "cuda":
                print("[capm] --amp 仅在 CUDA 上生效，当前保持 fp32")
        channel, im_size, num_classes, class_names, mean, std, dst_train, dst_test = \
            load_dataset(cfg["dataset"], cfg["data_path"])

        pool = build_embedder_pool(cfg, channel, num_classes, im_size, str(device))

        # Targets are tied to the frozen pool and reused only when its cache key matches.
        targets = precompute_targets_rank0_first(
            distributed=distributed,
            rank=rank,
            pool=pool,
            dataset=dst_train,
            num_classes=num_classes,
            ipc=int(cfg["ipc"]),
            batch_size=int(cfg["precompute"]["batch_size"]),
            kmeans_iterations=int(cfg["precompute"]["kmeans_iterations"]),
            seed=int(cfg["seed"]),
            cache_path=cfg["precompute"]["cache_path"].format(dataset=cfg["dataset"]),
            dataset_name=cfg["dataset"],
        )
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
        )
        run_name = args.run_name or f"{cfg['dataset']}_ipc{cfg['ipc']}"
        save_dir = os.path.join(cfg["paths"]["checkpoint_dir"], "distill", run_name)
        distiller.run(save_dir)
    finally:
        if distributed and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
