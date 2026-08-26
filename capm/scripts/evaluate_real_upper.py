"""真实数据上界评测：完整真实训练集训练评测架构 → 真实测试集 top1。

与合成数据评测共用同一套训练配方（eval 配置、DSA 增强、scheduler），
唯一区别是训练集从合成图换成全部真实训练图，作为数据集蒸馏的上界参考。

用法：
    python scripts/evaluate_real_upper.py --config config/methods/capm_cifar10_ipc10.yaml \
        --archs ConvNet3IN --seed 42 --json-path out.json
"""

import argparse
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch.utils.data import TensorDataset

from dataset import extract_all_images, load_dataset
from model.nets import get_net
from utils.config import load_recipe_config
from utils.diffaugment import DiffAugmentParams, diff_augment_official
from utils.evaluate import train_net
from utils.seed import set_seeds


def parse_args():
    p = argparse.ArgumentParser(description="真实数据上界评测")
    p.add_argument("--config", required=True, help="配置文件路径（提供配方与数据集）")
    p.add_argument("--archs", nargs="+", default=["ConvNet3IN"], help="评测架构")
    p.add_argument("--seed", type=int, default=None, help="覆盖 config.seed")
    p.add_argument("--repeats", type=int, default=None, help="覆盖 config eval.repeats")
    p.add_argument("--epochs", type=int, default=None, help="覆盖 config eval.epochs（冒烟用）")
    p.add_argument("--json-path", default=None, help="评测 JSON 输出路径")
    p.add_argument("--device", default="cuda")
    p.add_argument("--amp", action="store_true",
                   help="训练启用 bf16 autocast（仅 CUDA，默认关）")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_recipe_config(args.config)
    seed = args.seed if args.seed is not None else int(cfg["seed"])
    set_seeds(seed)
    channel, im_size, num_classes, class_names, mean, std, dst_train, dst_test = \
        load_dataset(cfg["dataset"], cfg["data_path"], normalization=cfg.get("normalization"))

    # Materialize the normalized real training set once so it matches the
    # synthetic-eval path (a plain TensorDataset plus the same DSA augment_fn).
    # extract_all_images 与逐张 DataLoader 扫描位级一致，但跳过 PIL 逐张解码。
    images = extract_all_images(dst_train)
    labels = torch.as_tensor(dst_train.targets).long()
    train_set = TensorDataset(images, labels)
    print(f"[real-upper] materialized train set: images={tuple(images.shape)}")

    ecfg = cfg["eval"]
    augment_fn = None
    if bool(ecfg.get("augment_train", False)):
        if not bool(cfg.get("dsa", False)):
            raise ValueError("augment_train currently requires dsa=True")
        if str(cfg.get("diffaug_impl", "local")) != "official":
            raise ValueError("augment_train currently supports diffaug_impl='official'")
        aug_params = DiffAugmentParams()
        dsa_strategy = str(cfg.get("dsa_strategy", "color_crop_cutout_flip_scale_rotate"))

        def augment_fn(batch: torch.Tensor) -> torch.Tensor:
            return diff_augment_official(batch, dsa_strategy, params=aug_params)

    repeats = args.repeats or int(ecfg.get("repeats", 1))
    accuracies = {}
    repeat_details = {}
    for arch in args.archs:
        repeat_accs = []
        for repeat_idx in range(int(repeats)):
            run_seed = int(seed) + repeat_idx
            print(f"[real-upper] arch={arch} repeat={repeat_idx + 1}/{repeats} seed={run_seed}")
            torch.manual_seed(run_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(run_seed)
            net = get_net(arch, channel, num_classes, im_size)
            repeat_accs.append(train_net(
                net,
                train_set,
                dst_test,
                epochs=int(args.epochs or ecfg["epochs"]),
                batch_size=int(ecfg["batch_size"]),
                lr=float(ecfg["lr"]),
                momentum=float(ecfg["momentum"]),
                weight_decay=float(ecfg["weight_decay"]),
                nesterov=bool(ecfg["nesterov"]),
                min_lr=float(ecfg["min_lr"]),
                device=args.device,
                print_freq=int(ecfg.get("print_freq", 50)),
                num_workers=int(ecfg["workers"]),
                augment_fn=augment_fn,
                scheduler_type=str(ecfg.get("scheduler", "cosine")),
                test_interval=int(args.epochs or ecfg["epochs"]),
                amp=args.amp,
            ))
        repeat_details[arch] = repeat_accs
        accuracies[arch] = statistics.fmean(repeat_accs)
        print(f"[real-upper] {arch}: test top1 = {accuracies[arch]:.2f} (repeats={repeat_accs})")

    print("[real-upper] summary=" + json.dumps(accuracies, indent=1))
    if args.json_path:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_path)), exist_ok=True)
        with open(args.json_path, "w", encoding="utf-8") as file:
            json.dump(
                {"source": "real_train_full", "accs": accuracies, "repeat_accs": repeat_details},
                file,
                ensure_ascii=False,
                indent=1,
            )
        print(f"[real-upper] wrote {args.json_path}")


if __name__ == "__main__":
    main()
