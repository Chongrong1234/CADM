"""Smoke coverage for M3D (factor decode + ipm loop + per-class steps)."""

import json

import torch
from torch.utils.data import TensorDataset

from method.distribution_matching import M3D


def _dataset(seed: int) -> TensorDataset:
    generator = torch.Generator().manual_seed(seed)
    images = torch.randn(8, 3, 32, 32, generator=generator)
    labels = torch.tensor([0] * 4 + [1] * 4)
    dataset = TensorDataset(images, labels)
    dataset.targets = labels
    return dataset


def _cfg() -> dict:
    return {
        "dataset": "FAKE",
        "seed": 0,
        "ipc": 2,
        "model": "ConvNet3IN",
        "init": "mix",
        "factor": 2,
        "ipm": 2,
        "image_momentum": 0.5,
        "kernel_scales": [0.25, 0.5, 1.0, 2.0, 4.0],
        "dsa": False,
        "diffaug_impl": "official",
        "distill": {"iterations": 3, "image_lr": 0.1, "batch_real_per_class": 4, "log_interval": 1},
        "dataset_info": {
            "channel": 3,
            "im_size": [32, 32],
            "num_classes": 2,
            "class_names": ["0", "1"],
            "mean": [0.0, 0.0, 0.0],
            "std": [1.0, 1.0, 1.0],
        },
    }


def test_m3d_smoke_decodes_factor_and_clamps(tmp_path):
    method = M3D(_cfg(), _dataset(1), _dataset(2), device="cpu")
    method.out_dir = tmp_path
    result = method.distill()

    # factor=2 expands every stored image into 4 upsampled crops (official
    # evaluation trains on the decoded set).
    assert result["images"].shape == (2 * 2 * 4, 3, 32, 32)
    assert result["labels"].tolist() == [0] * 8 + [1] * 8
    # With mean=0/std=1 the valid normalized range is [0, 1]; the per-iteration
    # clamp must keep the returned pixels inside it.
    assert torch.isfinite(result["images"]).all()
    assert float(result["images"].min()) >= 0.0
    assert float(result["images"].max()) <= 1.0
    assert result["info"]["stored_ipc"] == 2
    assert result["info"]["expanded_samples"] == 16
    with open(tmp_path / "history.json", encoding="utf-8") as file:
        history = json.load(file)
    assert len(history) == 3
    assert all(torch.isfinite(torch.tensor(item["loss"])) for item in history)


def test_m3d_factor_one_matches_base_artifact_shape(tmp_path):
    cfg = _cfg()
    cfg["factor"] = 1
    cfg["init"] = "real"
    method = M3D(cfg, _dataset(1), _dataset(2), device="cpu")
    method.out_dir = tmp_path
    result = method.distill()

    assert result["images"].shape == (4, 3, 32, 32)
    assert result["labels"].tolist() == [0, 0, 1, 1]
    assert result["info"]["expanded_samples"] == 4
