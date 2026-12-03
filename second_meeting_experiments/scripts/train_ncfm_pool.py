"""Pretrain the official NCFM ConvNet init/trained model pool without augmentation.

The public NCFM configuration uses 20 randomly initialized ConvNets, each
trained for 60 epochs. This script can run disjoint model ranges on different
GPUs and writes atomic per-model init/trained checkpoints.
"""

import argparse
import copy
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataset import load_dataset
from model.nets import get_net
from utils.distributed import add_distributed_args, setup_distributed
from utils.evaluate import train_net
from utils.seed import set_seeds


def parse_args():
    parser = argparse.ArgumentParser(description="Pretrain NCFM model pool")
    parser.add_argument("--dataset", default="CIFAR10")
    parser.add_argument("--data-path", default=None,
                        help="data root; defaults to $CADM_DATA_ROOT or the built-in default")
    parser.add_argument("--normalization", default="dm_official")
    parser.add_argument("--arch", default="ConvNet")
    parser.add_argument("--num-models", type=int, default=20)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ckpt-dir", default="checkpoints/ncfm_official")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--amp", action="store_true",
                        help="池训练启用 bf16 autocast（仅 CUDA，默认关）")
    add_distributed_args(parser)
    return parser.parse_args()


def save_state(path: Path, state_dict, **metadata):
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save({**metadata, "state_dict": state_dict}, tmp_path)
    os.replace(tmp_path, path)


def main():
    args = parse_args()
    end = args.num_models if args.end is None else min(args.end, args.num_models)
    if not 0 <= args.start < end <= args.num_models:
        raise ValueError(f"invalid model range [{args.start}, {end})")

    dist_ctx = setup_distributed(args.device, args.distributed, args.ddp_backend,
                                 args.local_rank)
    try:
        set_seeds(args.seed)
        channel, im_size, num_classes, _, _, _, dst_train, dst_test = load_dataset(
            args.dataset, args.data_path, normalization=args.normalization
        )
        root = Path(args.ckpt_dir) / args.dataset
        root.mkdir(parents=True, exist_ok=True)

        for model_id in range(args.start, end):
            # DDP：模型按 rank 交错分片；model_seed=seed+id*1009 自带确定性，
            # 分片不改变任何模型的训练结果。
            if (model_id - args.start) % dist_ctx.world_size != dist_ctx.rank:
                continue
            init_path = root / f"premodel{model_id}_init.pt"
            trained_path = root / f"premodel{model_id}_trained.pt"
            if init_path.exists() and trained_path.exists():
                print(f"[ncfm-pool] skip model {model_id}: checkpoints exist")
                continue

            model_seed = int(args.seed) + model_id * 1009
            set_seeds(model_seed)
            net = get_net(args.arch, channel, num_classes, im_size)
            init_state = copy.deepcopy(net.state_dict())
            print(
                f"[ncfm-pool] model={model_id} range=[{args.start},{end}) "
                f"epochs={args.epochs} batch={args.batch_size} augmentation=none "
                f"rank={dist_ctx.rank}"
            )
            accuracy = train_net(
                net,
                dst_train,
                dst_test,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=0.1,
                momentum=0.9,
                weight_decay=5e-4,
                nesterov=False,
                min_lr=0.0,
                device=str(dist_ctx.device),
                print_freq=0,
                num_workers=8,
                augment_fn=None,
                scheduler_type="step_milestones",
                test_interval=args.epochs,
                amp=args.amp,
            )
            save_state(
                init_path,
                init_state,
                arch=args.arch,
                model_id=model_id,
                epoch=0,
                augmentation="none",
            )
            save_state(
                trained_path,
                net.state_dict(),
                arch=args.arch,
                model_id=model_id,
                epoch=args.epochs,
                acc=accuracy,
                augmentation="none",
            )
            print(f"[ncfm-pool] model={model_id} trained acc={accuracy:.2f}")
        dist_ctx.barrier()
    finally:
        dist_ctx.cleanup()


if __name__ == "__main__":
    main()
