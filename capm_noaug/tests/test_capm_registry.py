"""CAPM 并入注册框架：默认配置严格合并、配方补丁主导性与注册适配器 smoke（无增强版）。"""

import json
from pathlib import Path

import torch
import yaml

import method  # noqa: F401  触发全方法注册（含 capm）
from model.nets import get_net
from registry import get_method, method_kind
from utils.config import load_method_config

from conftest import make_tiny_dataset

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config" / "methods"
CAPM_RECIPES = sorted(CONFIG_DIR.glob("capm_*.yaml"))


def _flatten(mapping, prefix=""):
    leaves = {}
    for key, value in mapping.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            leaves.update(_flatten(value, path))
        else:
            leaves[path] = value
    return leaves


def test_capm_registered_as_distiller():
    assert method_kind("capm") == "distiller"
    assert get_method("capm") is not None


def test_capm_recipes_merge_as_valid_patches():
    """所有 capm_* 配方都能严格合并，且配方的每个叶子键在合并后主导默认值。"""
    assert CAPM_RECIPES, "未找到任何 capm_* 配方"
    for recipe_path in CAPM_RECIPES:
        recipe = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
        merged = _flatten(load_method_config("capm", user_config=str(recipe_path)))
        for key, value in _flatten(recipe).items():
            assert merged[key] == value, f"{recipe_path.name}: '{key}' 未主导合并结果"


def test_capm_debug_recipe_defaults_match_engine():
    """debug 配方省略的键，合并后等于引擎原 .get() 缺省（行为不漂移）。"""
    cfg = load_method_config(
        "capm", user_config=str(CONFIG_DIR / "capm_debug_cifar10.yaml")
    )
    assert cfg["np_balance"]["enabled"] is False
    assert cfg["normalization"] is None
    assert cfg["model"] == "MLP"
    assert cfg["distill"]["batch_real_per_class"] == 1
    assert cfg["initialization"]["ckpt_dir"] is None
    assert cfg["initialization"]["cache_path"] is None
    # 无增强工程：合并后的配置全集不得出现增强/分解键。
    assert "dsa" not in cfg
    assert "factor" not in cfg


def _write_pool_checkpoints(root: Path) -> None:
    checkpoint_root = root / "embedders" / "Tiny"
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(7)
    net = get_net("MLP", channel=3, num_classes=2, im_size=(32, 32))
    for epoch in (1, 2):
        torch.save({"state_dict": net.state_dict()}, checkpoint_root / f"MLP_epoch{epoch}.pt")


def test_capm_registry_adapter_smoke(tmp_path):
    """注册路径端到端：CAPM(cfg, train, test, device).run() 产出标准产物。"""
    _write_pool_checkpoints(tmp_path)
    cfg = {
        "dataset": "Tiny",
        "seed": 0,
        "ipc": 2,
        "lambda_np": 1.0,
        "init": "real",
        "pool": {
            "archs": ["MLP"],
            "checkpoint_epochs": [1, 2],
            "ckpt_dir": str(tmp_path / "embedders"),
        },
        "precompute": {
            "batch_size": 4,
            "kmeans_iterations": 3,
            "cache_path": str(tmp_path / "prototypes.pt"),
        },
        "distill": {
            "iterations": 2,
            "image_lr": 0.1,
            "log_interval": 1,
            "save_interval": 2,
        },
        "paths": {"results_dir": str(tmp_path / "results")},
        "dataset_info": {
            "channel": 3,
            "im_size": [32, 32],
            "num_classes": 2,
            "class_names": ["a", "b"],
            "mean": [0.5, 0.5, 0.5],
            "std": [0.5, 0.5, 0.5],
        },
    }
    out_dir = get_method("capm")(cfg, make_tiny_dataset(4), None, "cpu").run()

    artifact = torch.load(out_dir / "artifact.pt", map_location="cpu", weights_only=True)
    assert artifact["images"].shape == (4, 3, 32, 32)
    assert artifact["labels"].tolist() == [0, 0, 1, 1]
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["method"] == "capm"
    assert meta["kind"] == "distiller"
    assert meta["config"]["dataset"] == "Tiny"
    assert "final_loss" in meta
