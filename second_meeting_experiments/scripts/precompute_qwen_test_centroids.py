"""Build signed Qwen target and initialization caches before formal runs.

Formal Qwen Oracle distillation is read-only with respect to this expensive
cache.  This explicit entry point prevents concurrent lambda/seed jobs from
loading an 8B model and racing to recompute the same targets.
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import method  # noqa: F401  Register all methods.
from dataset import dataset_info, load_dataset
from registry import get_method
from utils.config import load_method_config
from utils.profiling import nvtx_range, print_profiling_banner, profile_run
from utils.seed import set_seeds


def parse_args():
    parser = argparse.ArgumentParser(
        description="Precompute signed Qwen target and herding caches"
    )
    parser.add_argument("--method", default="dm_qwen_vl_oracle_centroid")
    parser.add_argument(
        "--config",
        default="config/methods/dm_qwen_vl_oracle_centroid.yaml",
    )
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--profile", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_method_config(
        args.method,
        user_config=args.config,
        overrides=args.override,
    )
    cfg["qwen_oracle"]["require_precomputed_cache"] = False
    if str(cfg.get("init", "real")) == "qwen_herding":
        cfg["initialization"]["require_precomputed_cache"] = False
    set_seeds(int(cfg.get("seed", 0)))
    print_profiling_banner()

    with nvtx_range("precompute_qwen.load_dataset"):
        info = load_dataset(
            cfg["dataset"], cfg["data_path"], normalization=cfg.get("normalization")
        )
    channel, im_size, num_classes, class_names, mean, std, dst_train, dst_test = info
    cfg["dataset_info"] = dataset_info(
        cfg["dataset"], channel, im_size, num_classes, class_names, mean, std
    )
    cache_path = Path(str(cfg["qwen_oracle"]["test_centroid_cache"]))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if not os.access(cache_path.parent, os.W_OK):
        raise PermissionError(
            "Qwen centroid cache directory is not writable for the current user: "
            f"{cache_path.parent}. Choose a writable cache path or run with the "
            "account that owns the shared checkpoint directory."
        )
    with profile_run("precompute_qwen_test_centroids", enabled=True if args.profile else None):
        with nvtx_range("precompute_qwen.build", color="green"):
            method_cls = get_method(args.method)
            instance = method_cls(cfg, dst_train, dst_test, args.device)
    if not cache_path.is_file():
        raise RuntimeError(f"Qwen centroid cache was not created: {cache_path}")
    print(
        f"[precompute_qwen] cache={cache_path} "
        f"shape={tuple(instance.test_centroids.shape)}"
    )
    if str(cfg.get("init", "real")) == "qwen_herding":
        print(
            "[precompute_qwen] initialization_cache="
            f"{cfg['initialization']['ranked_indices_cache']}"
        )


if __name__ == "__main__":
    main()
