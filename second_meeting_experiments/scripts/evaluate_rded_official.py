"""Evaluate an RDED artifact with the released RDED paper protocol.

This is deliberately not the common CADM evaluator.  Use
``evaluate_synthetic.py`` for an apples-to-apples DM/CAPM comparison and this
script only for the additional paper-protocol RDED number.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataset import load_dataset
from utils.config import load_recipe_config
from utils.profiling import nvtx_range, print_profiling_banner, profile_run
from utils.rded_evaluate import evaluate_rded_paper_protocol
from utils.seed import set_seeds


def parse_args():
    parser = argparse.ArgumentParser(description="RDED official paper-protocol evaluator")
    parser.add_argument("--config", required=True)
    parser.add_argument("--syn", required=True, help="RDED artifact.pt")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None, help="smoke-test override")
    parser.add_argument("--json-path", default=None)
    parser.add_argument("--profile", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_recipe_config(args.config)
    if cfg["dataset"] not in {"CIFAR10", "CIFAR100"}:
        raise ValueError("official RDED paper evaluator currently supports CIFAR only")
    paper_cfg = cfg["paper_eval"]
    seed = int(cfg["seed"] if args.seed is None else args.seed)
    set_seeds(seed)
    print_profiling_banner()
    with nvtx_range("rded_paper_eval.load_dataset"):
        channel, im_size, num_classes, _, mean, std, _, dst_test = load_dataset(
            cfg["dataset"],
            cfg["data_path"],
            normalization=cfg.get("normalization"),
        )
    if channel != 3:
        raise ValueError("RDED paper evaluator requires RGB data")
    artifact = torch.load(args.syn, map_location="cpu", weights_only=True)
    epochs = int(args.epochs if args.epochs is not None else paper_cfg["epochs"])
    with profile_run("rded_official_evaluate", enabled=True if args.profile else None):
        with nvtx_range("rded_paper_eval.run", color="green"):
            result = evaluate_rded_paper_protocol(
                artifact,
                dst_test,
                dataset_mean=mean,
                dataset_std=std,
                num_classes=num_classes,
                im_size=tuple(im_size),
                observer_checkpoint=str(cfg["rded"]["observer"]["checkpoint"]),
                observer_state_key=str(cfg["rded"]["observer"]["state_key"]),
                factor=int(cfg["rded"]["factor"]),
                epochs=epochs,
                batch_size=int(paper_cfg["batch_size"]),
                workers=int(paper_cfg["workers"]),
                adamw_lr=float(paper_cfg["adamw_lr"]),
                adamw_weight_decay=float(paper_cfg["adamw_weight_decay"]),
                temperature=float(paper_cfg["temperature"]),
                cutmix_alpha=float(paper_cfg["cutmix_alpha"]),
                max_scale_crops=float(paper_cfg["max_scale_crops"]),
                gradient_accumulation_steps=int(
                    paper_cfg["gradient_accumulation_steps"]
                ),
                test_interval=int(paper_cfg["test_interval"]),
                select_after_fraction=float(paper_cfg["select_after_fraction"]),
                jpeg_roundtrip=bool(paper_cfg["jpeg_roundtrip"]),
                device=args.device,
            )
    json_path = args.json_path or os.path.join(
        cfg["paths"]["log_dir"],
        f"rded_paper_eval_{cfg['dataset']}_ipc{cfg['ipc']}_seed{seed}.json",
    )
    os.makedirs(os.path.dirname(os.path.abspath(json_path)), exist_ok=True)
    payload = {
        "protocol": "official_rded_paper_retraining",
        "syn": args.syn,
        "seed": seed,
        "best_top1": result.best_top1,
        "best_epoch": result.best_epoch,
        "curve": result.curve,
        "teacher": result.teacher_provenance,
        "config": paper_cfg,
    }
    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=1)
    print(
        f"[rded-paper] best_top1={result.best_top1:.2f} "
        f"epoch={result.best_epoch} -> {json_path}"
    )


if __name__ == "__main__":
    main()
