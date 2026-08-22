"""Smoke and fidelity coverage for DSDM.

Covers the official-implementation alignment points:
- mix init + factor-2 decode + per-iteration pixel clamp;
- condensation augmentation is the official aug_type (color_crop_cutout) with
  every family applied (aug_mode "M"), while dsa_strategy stays eval-only;
- the historical-prototype term enters the loss with weight/D scaling;
- the shipped dsdm.yaml pins the official hyperparameters.
"""

import json

import torch
from torch.utils.data import TensorDataset

import method.dsdm as dsdm_module
from method.dsdm import DSDM
from model.nets import get_net
from utils.config import load_method_config


class _FakePool:
    """Minimal EmbedderPool stand-in: one frozen ConvNet3IN view, no checkpoints."""

    def __init__(self, channel: int, num_classes: int, im_size, device: str, **kwargs):
        self.net = get_net("ConvNet3IN", channel, num_classes, tuple(im_size)).to(device).eval()
        self.net.requires_grad_(False)

    def sample_views(self, count, generator, weights=None):
        return [(0, 0)] * count

    def get(self, view):
        return self.net

    def view_name(self, view) -> str:
        return "ConvNet3IN_fake"

    @staticmethod
    def forward_embed(net, images):
        with net.embedding_recorder:
            net(images)
            return net.embedding_recorder.embedding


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
        "decode_type": "single",
        "decoder_pad_value": 0.0,
        "batch_syn_max": 256,
        "metric": "mse",
        "cov_weight": 50.0,
        "smooth_start_iteration": 2,
        "smooth_factor": 0.99,
        "history_prototype_weight": 0.2,
        "dsa": True,
        "dsa_strategy": "color_crop_flip_scale_rotate",
        "distill_dsa_strategy": "color_crop_cutout",
        "dsa_pad": 4,
        "diffaug_impl": "official",
        "pool": {"archs": ["ConvNet"], "checkpoint_epochs": [20], "ckpt_dir": "unused"},
        "distill": {
            "iterations": 3,
            "image_lr": 0.1,
            "image_momentum": 0.5,
            "batch_real_per_class": 4,
            "log_interval": 1,
        },
        "dataset_info": {
            "channel": 3,
            "im_size": [32, 32],
            "num_classes": 2,
            "class_names": ["0", "1"],
            "mean": [0.0, 0.0, 0.0],
            "std": [1.0, 1.0, 1.0],
        },
    }


def _make_dsdm(cfg: dict, tmp_path, monkeypatch) -> DSDM:
    monkeypatch.setattr(dsdm_module, "EmbedderPool", _FakePool)
    method = DSDM(cfg, _dataset(1), _dataset(2), device="cpu")
    method.out_dir = tmp_path
    return method


def test_dsdm_smoke_decodes_clamps_and_writes_history(tmp_path, monkeypatch):
    method = _make_dsdm(_cfg(), tmp_path, monkeypatch)
    result = method.distill()

    # factor=2 expands every stored image into 4 upsampled crops.
    assert result["images"].shape == (2 * 2 * 4, 3, 32, 32)
    assert result["labels"].tolist() == [0] * 8 + [1] * 8
    # With mean=0/std=1 the valid normalized range is [0, 1]; the per-iteration
    # clamp (official [0,1] pixel clamp) must keep the artifact inside it.
    assert torch.isfinite(result["images"]).all()
    assert float(result["images"].min()) >= 0.0
    assert float(result["images"].max()) <= 1.0
    assert result["info"]["expanded_samples"] == 16

    with open(tmp_path / "history.json", encoding="utf-8") as file:
        history = json.load(file)
    assert len(history) == 3
    assert all(torch.isfinite(torch.tensor(item["loss"])) for item in history)
    assert all(item["view"] == "ConvNet3IN_fake" for item in history)


def test_dsdm_distill_augmentation_matches_official(tmp_path, monkeypatch):
    method = _make_dsdm(_cfg(), tmp_path, monkeypatch)

    # Official condensation aug: aug_type=color_crop_cutout with color+crop+cutout
    # all applied (not the single-family "S" sampling); dsa_strategy is eval-only.
    assert method.distill_dsa_strategy == "color_crop_cutout"
    assert method.distill_aug_params.aug_mode == "M"
    assert method.image_min is not None and method.image_max is not None
    assert float(method.image_min.min()) == 0.0
    assert float(method.image_max.max()) == 1.0

    real = torch.randn(4, 3, 32, 32, generator=torch.Generator().manual_seed(3))
    synthetic = real.clone()
    real_aug, synthetic_aug = method._augment_pair(real, synthetic)
    assert real_aug.shape == real.shape and synthetic_aug.shape == synthetic.shape
    # Siamese application: identical inputs must stay identical.
    assert torch.allclose(real_aug, synthetic_aug)
    # aug_mode "M" must actually transform the batch.
    assert not torch.allclose(real_aug, real)


def test_dsdm_history_prototype_loss_weighting(tmp_path, monkeypatch):
    method = _make_dsdm(_cfg(), tmp_path, monkeypatch)
    net = method.pool.get((0, 0))

    generator = torch.Generator().manual_seed(5)
    real_images = torch.randn(6, 3, 32, 32, generator=generator)
    synthetic_images = torch.randn(4, 3, 32, 32, generator=generator)

    loss_plain = method._loss(net, real_images, synthetic_images, None)
    with torch.no_grad():
        features = dsdm_module.EmbedderPool.forward_embed(net, synthetic_images)
    prototype = features.mean(dim=0)
    dim = prototype.numel()
    prior = torch.zeros_like(prototype)
    loss_smooth = method._loss(net, real_images, synthetic_images, prior)

    expected_extra = 0.2 * prototype.pow(2).sum() / dim
    assert torch.allclose(loss_smooth - loss_plain, expected_extra, atol=1e-5)
    assert float(loss_plain) > 0.0


def test_dsdm_yaml_pins_official_hyperparameters():
    cfg = load_method_config("dsdm")

    assert cfg["init"] == "mix"  # official forces mix init when factor > 1
    assert cfg["factor"] == 2
    assert cfg["decode_type"] == "single"
    assert cfg["metric"] == "mse"
    assert cfg["cov_weight"] == 50.0
    assert cfg["history_prototype_weight"] == 0.2
    assert cfg["smooth_factor"] == 0.99
    assert cfg["smooth_start_iteration"] == 2000
    assert cfg["batch_syn_max"] == 256
    assert cfg["distill_dsa_strategy"] == "color_crop_cutout"
    assert cfg["dsa_strategy"] == "color_crop_flip_scale_rotate"
    assert cfg["diffaug_impl"] == "official"
    assert cfg["pool"]["archs"] == ["ConvNet"]
    assert cfg["pool"]["checkpoint_epochs"] == [20]
    assert cfg["distill"]["iterations"] == 10000
    assert cfg["distill"]["image_lr"] == 0.1
    assert cfg["distill"]["image_momentum"] == 0.5
    assert cfg["distill"]["batch_real_per_class"] == 256
