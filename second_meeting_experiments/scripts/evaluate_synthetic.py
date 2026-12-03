"""合成数据评测入口：加载 .pt → 在给定架构上按 DeepCore SGD 配方训练 → 真实测试集 top1。

用法：
    python scripts/evaluate_synthetic.py --config config/methods/capm_cifar10_ipc10.yaml \
        --syn checkpoints/distill/CIFAR10_ipc10/syn_final.pt --archs ConvNet3 VGG11 --epochs 200
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataset import load_dataset
from utils.config import load_recipe_config
from utils.distributed import add_distributed_args, setup_distributed
from utils.evaluate import evaluate_syn
from utils.seed import set_seeds


def parse_args():
    p = argparse.ArgumentParser(description="CAPM 合成数据评测")
    p.add_argument("--config", required=True, help="配置文件路径（提供配方与测试集）")
    p.add_argument("--syn", required=True, help="合成数据 .pt 路径（distill 产物）")
    p.add_argument("--archs", nargs="+", default=None, help="评测架构，默认 [ConvNet3]")
    p.add_argument("--epochs", type=int, default=None, help="覆盖 config 的 eval.epochs")
    p.add_argument("--repeats", type=int, default=None, help="覆盖 config 的 eval.repeats")
    p.add_argument("--seed", type=int, default=None, help="覆盖 config.seed")
    p.add_argument("--json-path", default=None, help="覆盖评测 JSON 输出路径")
    p.add_argument(
        "--test-interval",
        type=int,
        default=None,
        help="每隔多少个 epoch 记录一次真实测试集 loss/top1（默认读配置）",
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--amp", action="store_true",
                   help="评测训练启用 bf16 autocast（仅 CUDA，默认关）")
    add_distributed_args(p)
    return p.parse_args()


def main():
    args = parse_args()
    dist_ctx = setup_distributed(args.device, args.distributed, args.ddp_backend,
                                 args.local_rank)
    try:
        cfg = load_recipe_config(args.config)
        seed = args.seed if args.seed is not None else int(cfg["seed"])
        set_seeds(seed)
        channel, im_size, num_classes, class_names, mean, std, dst_train, dst_test = \
            load_dataset(cfg["dataset"], cfg["data_path"], normalization=cfg.get("normalization"))

        ecfg = cfg["eval"]
        archs = args.archs or ["ConvNet3"]
        syn_stem = os.path.splitext(os.path.basename(args.syn))[0]
        json_path = args.json_path or os.path.join(
            cfg["paths"]["log_dir"],
            f"eval_{cfg['dataset']}_{syn_stem}.json",
        )
        evaluate_syn(
            args.syn, archs, dst_test,
            channel=channel, num_classes=num_classes, im_size=im_size,
            epochs=args.epochs or int(ecfg["epochs"]), batch_size=int(ecfg["batch_size"]),
            lr=float(ecfg["lr"]), momentum=float(ecfg["momentum"]),
            weight_decay=float(ecfg["weight_decay"]), nesterov=bool(ecfg["nesterov"]),
            min_lr=float(ecfg["min_lr"]), device=str(dist_ctx.device),
            print_freq=int(ecfg.get("print_freq", 50)), seed=seed,
            num_workers=int(ecfg["workers"]), json_path=json_path,
            repeats=args.repeats or int(ecfg.get("repeats", 1)),
            augment_train=bool(ecfg.get("augment_train", False)),
            dsa_strategy=str(cfg.get("dsa_strategy", "color_crop_cutout_flip_scale_rotate")),
            dsa=bool(cfg.get("dsa", False)),
            diffaug_impl=str(cfg.get("diffaug_impl", "local")),
            scheduler_type=str(ecfg.get("scheduler", "cosine")),
            optimizer_type=str(ecfg.get("optimizer", "sgd")),
            adamw_lr=(float(ecfg["adamw_lr"]) if "adamw_lr" in ecfg else None),
            select_best=bool(ecfg.get("select_best", False)),
            test_interval=(
                int(args.test_interval)
                if args.test_interval is not None
                else (int(ecfg["test_interval"]) if "test_interval" in ecfg else None)
            ),
            amp=args.amp,
            dist_ctx=dist_ctx)
    finally:
        dist_ctx.cleanup()


if __name__ == "__main__":
    main()
