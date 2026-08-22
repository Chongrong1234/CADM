"""CAPM 蒸馏入口。

用法：
    python scripts/run_capm.py --config config/methods/capm_cifar10_ipc10.yaml [--run-name xxx]
"""

import argparse
from contextlib import contextmanager
import fcntl
import os
import sys

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from method.capm import CAPMDistiller, build_embedder_pool
from model.embedder_pool import EmbedderPool
from model.nets import get_net
from utils.config import load_recipe_config
from utils.capm_targets import precompute_targets
from utils.evaluate import train_net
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
    cache_extra: dict | None = None,
    cluster_method: str = "kmeans",
    hdbscan_min_cluster_size: int = 25,
    hdbscan_min_samples: int = 5,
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
            cache_extra=cache_extra,
            cluster_method=cluster_method,
            hdbscan_min_cluster_size=hdbscan_min_cluster_size,
            hdbscan_min_samples=hdbscan_min_samples,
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
            cache_extra=cache_extra,
            cluster_method=cluster_method,
            hdbscan_min_cluster_size=hdbscan_min_cluster_size,
            hdbscan_min_samples=hdbscan_min_samples,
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
            cache_extra=cache_extra,
            cluster_method=cluster_method,
            hdbscan_min_cluster_size=hdbscan_min_cluster_size,
            hdbscan_min_samples=hdbscan_min_samples,
        )
    dist.barrier()
    return targets


def _real_checkpoint_dir(path: str) -> str:
    return os.path.realpath(os.path.abspath(path))


def _initialization_uses_pool_checkpoint_dir(cfg: dict) -> bool:
    initialization = cfg["initialization"]
    init_dir = initialization.get("ckpt_dir", cfg["pool"]["ckpt_dir"])
    return _real_checkpoint_dir(init_dir) == _real_checkpoint_dir(cfg["pool"]["ckpt_dir"])


def _initialization_target_in_pool_config(cfg: dict) -> bool:
    initialization = cfg["initialization"]
    return (
        _initialization_uses_pool_checkpoint_dir(cfg)
        and initialization["target_arch"] in cfg["pool"]["archs"]
        and int(initialization["target_checkpoint_epoch"]) in {
            int(epoch) for epoch in cfg["pool"]["checkpoint_epochs"]
        }
    )


def _target_view_in_pool(cfg: dict, pool) -> bool:
    initialization = cfg["initialization"]
    if not _initialization_uses_pool_checkpoint_dir(cfg):
        return False
    try:
        pool.find_view(
            initialization["target_arch"],
            initialization["target_checkpoint_epoch"],
        )
    except ValueError:
        return False
    return True


def _initialization_cache_path(cfg: dict) -> str:
    initialization = cfg["initialization"]
    template = initialization.get("cache_path")
    values = {
        "dataset": cfg["dataset"],
        "ipc": int(cfg["ipc"]),
        "seed": int(cfg["seed"]),
        "target_arch": initialization["target_arch"],
        "target_checkpoint_epoch": int(initialization["target_checkpoint_epoch"]),
    }
    if template:
        return template.format(**values)
    return os.path.join(
        cfg["paths"]["checkpoint_dir"],
        "cache",
        (
            "{dataset}_init_{target_arch}_epoch"
            "{target_checkpoint_epoch}_ipc{ipc}.pt"
        ).format(**values),
    )


def _target_checkpoint_dir(cfg: dict) -> str:
    initialization = cfg["initialization"]
    return os.path.join(
        initialization.get("ckpt_dir", cfg["pool"]["ckpt_dir"]),
        cfg["dataset"],
    )


def _target_checkpoint_path(cfg: dict) -> str:
    initialization = cfg["initialization"]
    return os.path.join(
        _target_checkpoint_dir(cfg),
        f"{initialization['target_arch']}_epoch"
        f"{int(initialization['target_checkpoint_epoch'])}.pt",
    )


def _target_snapshot_epochs(cfg: dict) -> dict[int, int]:
    initialization = cfg["initialization"]
    target_epoch = int(initialization["target_checkpoint_epoch"])
    configured = initialization.get("checkpoint_epochs", cfg["pool"]["checkpoint_epochs"])
    epochs = {int(epoch) for epoch in configured if int(epoch) <= target_epoch}
    epochs.add(target_epoch)
    return {epoch: epoch for epoch in sorted(epochs)}


def ensure_initialization_checkpoint(
    *,
    cfg: dict,
    train_set,
    test_set,
    channel: int,
    num_classes: int,
    im_size,
    device: torch.device,
    distributed: bool,
    rank: int,
):
    """Make the target-architecture checkpoint available before CAPM initializes."""
    initialization = cfg["initialization"]
    target_arch = initialization["target_arch"]
    target_epoch = int(initialization["target_checkpoint_epoch"])
    if _initialization_target_in_pool_config(cfg):
        if rank == 0:
            print(
                "[capm] initialize from matching pool checkpoint: "
                f"{target_arch}_epoch{target_epoch}"
            )
        return

    target_path = _target_checkpoint_path(cfg)
    if rank == 0 and not os.path.exists(target_path):
        tcfg = cfg["embedder_train"]
        snapshot_epochs = _target_snapshot_epochs(cfg)
        train_epochs = max(snapshot_epochs)
        ckpt_dir = _target_checkpoint_dir(cfg)
        os.makedirs(ckpt_dir, exist_ok=True)
        print(
            "[capm] target initialization checkpoint missing; training first: "
            f"{target_arch}_epoch{target_epoch} -> {target_path}"
        )
        print(
            "[capm] target checkpoint source="
            f"{initialization.get('ckpt_dir', cfg['pool']['ckpt_dir'])}, "
            f"snapshots={sorted(snapshot_epochs)}"
        )
        net = get_net(target_arch, channel, num_classes, im_size)
        train_net(
            net,
            train_set,
            test_set,
            epochs=train_epochs,
            batch_size=int(tcfg["batch_size"]),
            lr=float(tcfg["lr"]),
            momentum=float(tcfg["momentum"]),
            weight_decay=float(tcfg["weight_decay"]),
            nesterov=bool(tcfg["nesterov"]),
            min_lr=float(tcfg["min_lr"]),
            device=str(device),
            print_freq=int(tcfg.get("print_freq", 100)),
            snapshot_epochs=snapshot_epochs,
            snapshot_dir=ckpt_dir,
            snapshot_meta={
                "arch": target_arch,
                "role": "target_initialization",
            },
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if distributed:
        dist.barrier()
    if not os.path.exists(target_path):
        raise FileNotFoundError(f"target initialization checkpoint was not created: {target_path}")
    if rank == 0:
        print(f"[capm] target initialization checkpoint ready: {target_path}")


def initialization_medoids(
    *,
    cfg: dict,
    pool,
    dataset,
    channel: int,
    num_classes: int,
    im_size,
    device: torch.device,
    distributed: bool,
    rank: int,
    cache_extra: dict | None = None,
):
    if _target_view_in_pool(cfg, pool):
        return None

    initialization = cfg["initialization"]
    target_arch = initialization["target_arch"]
    target_epoch = int(initialization["target_checkpoint_epoch"])
    ckpt_dir = initialization.get("ckpt_dir", cfg["pool"]["ckpt_dir"])
    if rank == 0:
        print(
            "[capm] initialization target uses separate checkpoint source: "
            f"{target_arch}_epoch{target_epoch} from {ckpt_dir}"
        )

    init_pool = EmbedderPool(
        archs=[target_arch],
        checkpoint_epochs=[target_epoch],
        checkpoint_dir=ckpt_dir,
        dataset_name=cfg["dataset"],
        channel=channel,
        num_classes=num_classes,
        im_size=im_size,
        device=str(device),
    )
    init_targets = precompute_targets_rank0_first(
        distributed=distributed,
        rank=rank,
        pool=init_pool,
        dataset=dataset,
        num_classes=num_classes,
        ipc=int(cfg["ipc"]),
        batch_size=int(cfg["precompute"]["batch_size"]),
        kmeans_iterations=int(cfg["precompute"]["kmeans_iterations"]),
        seed=int(cfg["seed"]),
        cache_path=_initialization_cache_path(cfg),
        dataset_name=cfg["dataset"],
        cache_extra=cache_extra,
        cluster_method=str(cfg["precompute"].get("cluster_method", "kmeans")),
        hdbscan_min_cluster_size=int(cfg["precompute"].get("hdbscan_min_cluster_size", 25)),
        hdbscan_min_samples=int(cfg["precompute"].get("hdbscan_min_samples", 5)),
    )
    medoids = init_targets["views"][(0, 0)]["medoid_indices"]
    if torch.is_tensor(medoids):
        medoids = medoids.clone()
    else:
        # hdbscan_natural: variable-length per-class medoid lists.
        medoids = [class_medoids.clone() for class_medoids in medoids]
    del init_targets
    del init_pool
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return medoids


def _format_cache_path(template: str, cfg: dict, extra: dict | None = None) -> str:
    values = {
        "dataset": cfg["dataset"],
        "ipc": int(cfg["ipc"]),
        "seed": int(cfg["seed"]),
    }
    if extra:
        values.update(extra)
    return template.format(**values)


@contextmanager
def _file_lock(path: str):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    lock_path = path + ".lock"
    with open(lock_path, "w", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _init_strategy(cfg: dict) -> str:
    return str(cfg.get("init", "medoid" if "initialization" in cfg else "real"))


def main():
    args = parse_args()
    device, distributed, rank, world_size = setup_runtime(args)
    try:
        cfg = load_recipe_config(args.config)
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
        cache_extra = {"normalization": cfg.get("normalization", "default")}

        if _init_strategy(cfg) in ("medoid", "cluster"):
            with nvtx_range("capm.ensure_init_checkpoint"):
                ensure_initialization_checkpoint(
                    cfg=cfg,
                    train_set=dst_train,
                    test_set=dst_test,
                    channel=channel,
                    num_classes=num_classes,
                    im_size=im_size,
                    device=device,
                    distributed=distributed,
                    rank=rank,
                )

        with nvtx_range("capm.build_embedder_pool"):
            pool = build_embedder_pool(cfg, channel, num_classes, im_size, str(device))

        precompute_cfg = cfg["precompute"]
        target_cache_path = _format_cache_path(
            precompute_cfg["cache_path"],
            cfg,
        )

        # Targets are tied to the frozen pool and reused only when its cache key
        # matches. Parallel CAPM jobs can share a seed, so guard cache creation.
        with _file_lock(target_cache_path):
            with nvtx_range("capm.precompute_targets"):
                targets = precompute_targets_rank0_first(
                    distributed=distributed,
                    rank=rank,
                    pool=pool,
                    dataset=dst_train,
                    num_classes=num_classes,
                    ipc=int(cfg["ipc"]),
                    batch_size=int(precompute_cfg["batch_size"]),
                    kmeans_iterations=int(precompute_cfg["kmeans_iterations"]),
                    seed=int(cfg["seed"]),
                    cache_path=target_cache_path,
                    dataset_name=cfg["dataset"],
                    cache_extra=cache_extra,
                    cluster_method=str(precompute_cfg.get("cluster_method", "kmeans")),
                    hdbscan_min_cluster_size=int(precompute_cfg.get("hdbscan_min_cluster_size", 25)),
                    hdbscan_min_samples=int(precompute_cfg.get("hdbscan_min_samples", 5)),
                )
        init_medoid_indices = None
        if _init_strategy(cfg) in ("medoid", "cluster"):
            with nvtx_range("capm.initialization_medoids"):
                init_medoid_indices = initialization_medoids(
                    cfg=cfg,
                    pool=pool,
                    dataset=dst_train,
                    channel=channel,
                    num_classes=num_classes,
                    im_size=im_size,
                    device=device,
                    distributed=distributed,
                    rank=rank,
                    cache_extra=cache_extra,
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
