"""Train DANCE premodel pairs on real data.

The resulting files are consumed by ``method.dance.DANCEModelPool``:
``premodel{n}_init.pt`` and ``premodel{n}_trained.pt``.
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataset import load_dataset
from model.nets import get_net
from utils.config import load_method_config
from utils.diffaugment import DiffAugmentParams, diff_augment_official
from utils.distributed import add_distributed_args, setup_distributed
from utils.evaluate import train_net
from utils.seed import set_seeds


def parse_args():
    parser = argparse.ArgumentParser(description="训练 DANCE 初始/最终模型对")
    parser.add_argument("--config", default=None, help="可选 DANCE 配置覆盖文件")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--amp", action="store_true",
                        help="预训练启用 bf16 autocast（仅 CUDA，默认关）")
    add_distributed_args(parser)
    return parser.parse_args()


def main():
    args = parse_args()
    dist_ctx = setup_distributed(args.device, args.distributed, args.ddp_backend,
                                 args.local_rank)
    try:
        cfg = load_method_config("dance", user_config=args.config)
        channel, im_size, num_classes, _, _, _, dst_train, dst_test = load_dataset(
            cfg["dataset"], cfg["data_path"], normalization=cfg.get("normalization"))
        pretrain = cfg["pretrain"]
        directory = pretrain["dir"]
        os.makedirs(directory, exist_ok=True)
        augment_fn = None
        if bool(cfg.get("dsa", False)):
            aug_params = DiffAugmentParams()

            def augment_fn(batch):
                return diff_augment_official(
                    batch,
                    str(cfg.get("dsa_strategy", "color_crop_cutout_flip_scale_rotate")),
                    params=aug_params,
                )

        for index in range(int(pretrain["num_models"])):
            # DDP：模型按 rank 交错分片；每个模型 set_seeds(seed+index) 自带
            # 确定性随机流，分片不改变任何模型的训练结果。
            if index % dist_ctx.world_size != dist_ctx.rank:
                continue
            set_seeds(int(cfg["seed"]) + index)
            model = get_net(cfg["model"], channel, num_classes, im_size)
            initial_path = os.path.join(directory, f"premodel{index}_init.pt")
            final_path = os.path.join(directory, f"premodel{index}_trained.pt")
            torch.save({"state_dict": model.state_dict()}, initial_path)
            accuracy = train_net(
                model,
                dst_train,
                dst_test,
                epochs=int(pretrain["epochs"]),
                batch_size=int(pretrain["batch_size"]),
                lr=float(pretrain["lr"]),
                momentum=float(pretrain["momentum"]),
                weight_decay=float(pretrain["weight_decay"]),
                nesterov=bool(pretrain["nesterov"]),
                min_lr=float(pretrain["min_lr"]),
                device=str(dist_ctx.device),
                print_freq=int(pretrain["print_freq"]),
                augment_fn=augment_fn,
                scheduler_type=str(pretrain.get("scheduler", "cosine")),
                amp=args.amp,
            )
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "model_index": index,
                    "test_top1": accuracy,
                },
                final_path,
            )
            print(f"[train_dance_models] model={index} top1={accuracy:.2f} "
                  f"rank={dist_ctx.rank}")
        dist_ctx.barrier()
    finally:
        dist_ctx.cleanup()


if __name__ == "__main__":
    main()
