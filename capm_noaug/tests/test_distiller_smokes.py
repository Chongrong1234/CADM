"""CPU smoke tests: every registered distiller/selector on the tiny dataset.

Each distiller runs a couple of iterations and must return the standard
artifact: images [num_classes*ipc, C, H, W], labels = repeat_interleave,
finite pixels, and pixels inside the valid normalized range for the methods
that clamp per iteration (m3d / dance / ncfm / capm; dm / idm / iid / cafe do
not clamp — preserved from the reference engineering).
"""

import json

import pytest
import torch
from torch.utils.data import TensorDataset

from conftest import make_tiny_dataset
from model.nets import get_net


def _dataset_info(mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0)):
    return {
        "channel": 3,
        "im_size": [32, 32],
        "num_classes": 2,
        "class_names": ["0", "1"],
        "mean": list(mean),
        "std": list(std),
    }


def _paths(tmp_path):
    return {
        "results_dir": str(tmp_path / "results"),
        "checkpoint_dir": str(tmp_path / "checkpoints"),
        "log_dir": str(tmp_path / "logs"),
    }


def _check_artifact(result, ipc, num_classes=2, clamps=False):
    images, labels = result["images"], result["labels"]
    assert images.shape == (num_classes * ipc, 3, 32, 32)
    assert labels.tolist() == [0] * ipc + [1] * ipc
    assert torch.isfinite(images).all()
    if clamps:
        # mean=0/std=1 → 合法归一化区间为 [0, 1]。
        assert float(images.min()) >= 0.0
        assert float(images.max()) <= 1.0


def test_dm_smoke(tmp_path):
    from method.dm import DM

    cfg = {
        "dataset": "Tiny", "seed": 0, "ipc": 2, "model": "ConvNet3IN",
        "init": "real", "image_momentum": 0.5, "loss_reduction": "sum",
        "distill": {"iterations": 2, "image_lr": 0.1,
                    "batch_real_per_class": 4, "log_interval": 1},
        "paths": _paths(tmp_path), "dataset_info": _dataset_info(),
    }
    method = DM(cfg, make_tiny_dataset(1), make_tiny_dataset(2), "cpu")
    method.out_dir = tmp_path
    _check_artifact(method.distill(), ipc=2, clamps=False)


def test_m3d_smoke_clamps(tmp_path):
    from method.m3d import M3D

    cfg = {
        "dataset": "Tiny", "seed": 0, "ipc": 2, "model": "ConvNet3IN",
        "init": "real", "ipm": 2, "image_momentum": 0.5,
        "kernel_scales": [0.25, 0.5, 1.0, 2.0, 4.0],
        "distill": {"iterations": 3, "image_lr": 0.1,
                    "batch_real_per_class": 4, "log_interval": 1},
        "paths": _paths(tmp_path), "dataset_info": _dataset_info(),
    }
    method = M3D(cfg, make_tiny_dataset(1), make_tiny_dataset(2), "cpu")
    method.out_dir = tmp_path
    _check_artifact(method.distill(), ipc=2, clamps=True)
    with open(tmp_path / "history.json", encoding="utf-8") as file:
        assert len(json.load(file)) == 3


def test_cafe_smoke(tmp_path):
    from method.cafe import CAFE

    cfg = {
        "dataset": "Tiny", "seed": 0, "ipc": 2, "model": "ConvNet",
        "init": "noise", "beta": 0.01,
        "outer_max_steps": 2, "outer_window": 2, "outer_tolerance": 0.04,
        "inner_max_steps": 2, "inner_tolerance": 0.03,
        "network_lr": 0.01, "network_momentum": 0.0, "network_weight_decay": 0.0,
        "image_lr_milestones": [1200, 1600, 1800],
        "distill": {"iterations": 2, "image_lr": 0.1, "image_momentum": 0.5,
                    "batch_real_per_class": 4, "log_interval": 1},
        "paths": _paths(tmp_path), "dataset_info": _dataset_info(),
    }
    method = CAFE(cfg, make_tiny_dataset(1), make_tiny_dataset(2), "cpu")
    method.out_dir = tmp_path
    _check_artifact(method.distill(), ipc=2, clamps=False)


def _idm_cfg(tmp_path):
    return {
        "dataset": "Tiny", "seed": 0, "ipc": 2, "model": "ConvNet",
        "init": "real",
        "initial_networks": 2, "network_pool_size": 4,
        "network_generate_interval": 2, "network_push_num": 1,
        "match_networks": 1, "train_networks": 1, "network_train_steps": 1,
        "network_train_batch": 4, "network_lr": 0.01,
        "network_momentum": 0.9, "network_weight_decay": 0.0005,
        "syn_ce": True, "ce_weight": 0.5,
        "distill": {"iterations": 2, "image_lr": 0.1, "image_momentum": 0.5,
                    "batch_real_per_class": 4, "log_interval": 1},
        "paths": _paths(tmp_path), "dataset_info": _dataset_info(),
    }


def test_idm_smoke(tmp_path):
    from method.idm import IDM

    method = IDM(_idm_cfg(tmp_path), make_tiny_dataset(1), make_tiny_dataset(2), "cpu")
    method.out_dir = tmp_path
    _check_artifact(method.distill(), ipc=2, clamps=False)


def _write_auxiliary_resnet18_checkpoint(root):
    checkpoint_root = root / "embedders" / "Tiny"
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(11)
    net = get_net("ResNet18", channel=3, num_classes=2, im_size=(32, 32))
    torch.save({"state_dict": net.state_dict()}, checkpoint_root / "ResNet18_epoch40.pt")


def test_iid_smoke_with_tiny_auxiliary_pool(tmp_path):
    from method.iid import IID

    _write_auxiliary_resnet18_checkpoint(tmp_path)
    cfg = _idm_cfg(tmp_path)
    cfg.update(
        {
            "model": "ConvNet_GBN",
            "inter_feature_weight": 0.03,
            "auxiliary_dispersion_weight": 0.01,
            "auxiliary_pool": {
                "archs": ["ResNet18"],
                "checkpoint_epochs": [40],
                "ckpt_dir": str(tmp_path / "embedders"),
            },
        }
    )
    method = IID(cfg, make_tiny_dataset(1), make_tiny_dataset(2), "cpu")
    method.out_dir = tmp_path
    # IID 无 quadrant 扩展：产物严格等于每类 ipc 张。
    _check_artifact(method.distill(), ipc=2, clamps=False)


def _write_dance_pool(root, count=2):
    pool_dir = root / "dance_pool"
    pool_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(13)
    net = get_net("ConvNet", channel=3, num_classes=2, im_size=(32, 32))
    for index in range(count):
        init_state = net.state_dict()
        trained_state = {
            name: value + 0.1 if value.is_floating_point() else value
            for name, value in init_state.items()
        }
        torch.save({"state_dict": init_state}, pool_dir / f"premodel{index}_init.pt")
        torch.save({"state_dict": trained_state}, pool_dir / f"premodel{index}_trained.pt")
    return pool_dir


def test_dance_smoke_with_fake_pool(tmp_path):
    from method.dance import DANCE

    pool_dir = _write_dance_pool(tmp_path)
    cfg = {
        "dataset": "Tiny", "seed": 0, "ipc": 2, "model": "ConvNet",
        "init": "real", "calibration_steps": 1,
        "pretrain": {"dir": str(pool_dir), "num_models": 2},
        "distill": {"iterations": 2, "image_lr": 0.1, "image_momentum": 0.5,
                    "batch_real_per_class": 4, "log_interval": 1},
        "paths": _paths(tmp_path), "dataset_info": _dataset_info(),
    }
    method = DANCE(cfg, make_tiny_dataset(1), make_tiny_dataset(2), "cpu")
    method.out_dir = tmp_path
    _check_artifact(method.distill(), ipc=2, clamps=True)


def test_ncfm_smoke_with_fake_pool(tmp_path):
    from method.ncfm import NCFM

    pool_root = tmp_path / "ncfm_pool" / "Tiny"
    pool_root.mkdir(parents=True)
    state = get_net("ConvNet", 3, 2, (32, 32)).state_dict()
    for kind in ("init", "trained"):
        torch.save({"state_dict": state}, pool_root / f"premodel0_{kind}.pt")
    cfg = {
        "dataset": "Tiny", "seed": 0, "ipc": 2, "model": "ConvNet",
        "init": "real",
        "num_frequencies": 8, "loss_scale": 1.0,
        "amplitude_weight": 0.5, "phase_weight": 0.5,
        "pool": {"arch": "ConvNet", "num_models": 1,
                 "ckpt_dir": str(tmp_path / "ncfm_pool")},
        "distill": {"iterations": 2, "image_lr": 0.001,
                    "image_weight_decay": 0.0005,
                    "batch_real_per_class": 2, "log_interval": 1},
        "eval": {"epochs": 1},
        "paths": _paths(tmp_path), "dataset_info": _dataset_info(),
    }
    method = NCFM(cfg, make_tiny_dataset(1), make_tiny_dataset(2), "cpu")
    method.out_dir = tmp_path
    result = method.distill()
    _check_artifact(result, ipc=2, clamps=True)
    assert result["info"]["augmentation"] == "none"
    assert result["info"]["official_model_pool"] == 1


def test_random_selector_smoke(tmp_path):
    from method.random_baseline import RandomSelector

    cfg = {
        "dataset": "Tiny", "seed": 0, "ipc": 2,
        "paths": _paths(tmp_path), "dataset_info": _dataset_info(),
    }
    dataset = make_tiny_dataset(1)
    method = RandomSelector(cfg, dataset, None, "cpu")
    result = method.distill()
    indices = result["indices"]
    assert len(indices) == 4
    targets = torch.as_tensor(dataset.targets)
    assert int((targets[indices] == 0).sum()) == 2
    assert int((targets[indices] == 1).sum()) == 2
    # 无放回：索引不重复。
    assert len(set(int(i) for i in indices)) == 4
    # 同 seed 可复现。
    again = RandomSelector(cfg, dataset, None, "cpu").distill()
    assert (indices == again["indices"]).all()


def test_random_selector_rejects_insufficient_class_samples(tmp_path):
    from method.random_baseline import RandomSelector

    cfg = {
        "dataset": "Tiny", "seed": 0, "ipc": 8,
        "paths": _paths(tmp_path), "dataset_info": _dataset_info(),
    }
    with pytest.raises(ValueError, match="无法无放回抽取"):
        RandomSelector(cfg, make_tiny_dataset(1), None, "cpu").distill()
