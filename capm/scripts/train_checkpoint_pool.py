"""Train each architecture and save the configured epoch checkpoints.

用法：
    python scripts/train_checkpoint_pool.py --config config/methods/capm_cifar10_ipc10.yaml --archs all
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataset import load_dataset
from model.nets import get_net
from utils.config import load_recipe_config
from utils.diffaugment import DiffAugmentParams, diff_augment_official
from utils.evaluate import train_net
from utils.seed import set_seeds


def parse_args():
    p = argparse.ArgumentParser(description="CAPM checkpoint 池训练")
    p.add_argument("--config", required=True,
                   help="配方路径，如 config/methods/capm_cifar10_ipc10.yaml")
    p.add_argument("--archs", nargs="+", default=["all"],
                       help="要训练的架构名单，'all' 表示 config 中 pool.archs 全部")
    p.add_argument("--epochs", type=int, default=None, help="覆盖 config 的 embedder_train.epochs")
    p.add_argument("--dsa", action="store_true",
                   help="训练时对每个 batch 应用官方 DSA 增强（config 的 dsa_strategy）")
    p.add_argument("--ckpt-dir", default=None,
                   help="覆盖 config 的 pool.ckpt_dir（DSA 池应与默认池分目录存放）")
    p.add_argument("--device", default="cuda")
    p.add_argument("--amp", action="store_true",
                   help="池训练启用 bf16 autocast（仅 CUDA，默认关）")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_recipe_config(args.config)
    set_seeds(int(cfg["seed"]))
    device = args.device
    channel, im_size, num_classes, class_names, mean, std, dst_train, dst_test = \
        load_dataset(cfg["dataset"], cfg["data_path"], normalization=cfg.get("normalization"))

    archs = cfg["pool"]["archs"] if args.archs == ["all"] else args.archs
    tcfg = cfg["embedder_train"]
    epochs = args.epochs or int(tcfg["epochs"])
    snapshot_epochs = {int(epoch): int(epoch) for epoch in cfg["pool"]["checkpoint_epochs"]}
    if any(epoch > epochs for epoch in snapshot_epochs):
        raise ValueError("pool.checkpoint_epochs 不能大于 embedder_train.epochs")
    ckpt_dir = os.path.join(args.ckpt_dir or cfg["pool"]["ckpt_dir"], cfg["dataset"])

    augment_fn = None
    if args.dsa:
        if str(cfg.get("diffaug_impl", "local")) != "official":
            raise ValueError("--dsa 需要 diffaug_impl='official'")
        dsa_strategy = str(cfg.get("dsa_strategy", "color_crop_cutout_flip_scale_rotate"))
        aug_params = DiffAugmentParams()

        def augment_fn(batch):
            return diff_augment_official(batch, dsa_strategy, params=aug_params)

    for arch in archs:
        net = get_net(arch, channel, num_classes, im_size)
        print(f"[train_checkpoint_pool] {arch} @ {cfg['dataset']}: epochs={epochs}, "
              f"checkpoints={sorted(snapshot_epochs)}, dsa={args.dsa}, ckpt_dir={ckpt_dir}")
        train_net(net, dst_train, dst_test,
                  epochs=epochs, batch_size=int(tcfg["batch_size"]),
                  lr=float(tcfg["lr"]), momentum=float(tcfg["momentum"]),
                  weight_decay=float(tcfg["weight_decay"]), nesterov=bool(tcfg["nesterov"]),
                  min_lr=float(tcfg["min_lr"]), device=device,
                  print_freq=int(tcfg.get("print_freq", 100)),
                  augment_fn=augment_fn,
                  snapshot_epochs=snapshot_epochs, snapshot_dir=ckpt_dir,
                  snapshot_meta={"arch": arch}, amp=args.amp)


if __name__ == "__main__":
    main()
