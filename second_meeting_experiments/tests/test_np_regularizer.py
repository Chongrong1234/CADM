"""Coverage for the plug-and-play NP regularizer and its distiller wiring."""

import json

import pytest
import torch
from torch.utils.data import TensorDataset

from loss.capm import ema_tanh_balanced_loss
from method.distribution_matching import DM
from method.gradient_matching import DC
from method.np_regularizer import NPRegularizer


class _FakePool:
    def __init__(self, views=((0, 0), (0, 1))):
        self.views = list(views)

    def sample_views(self, count, generator, weights=None):
        return [self.views[i % len(self.views)] for i in range(count)]

    def get(self, view):
        return torch.nn.Identity()

    @staticmethod
    def forward_embed(net, images):
        return images.flatten(1)


def _targets(views, num_classes, dim, k=3):
    generator = torch.Generator().manual_seed(123)
    return {
        "views": {
            view: {
                "feature_mean": torch.zeros(dim),
                "feature_std": torch.ones(dim),
                "prototypes": [
                    torch.randn(k, dim, generator=generator)
                    for _ in range(num_classes)
                ],
                "prototype_weights": None,
            }
            for view in views
        }
    }


def _np_cfg(**overrides):
    cfg = {
        "lambda_np": 1.0,
        "prototype_matching": "random",
        "np_balance": {
            "enabled": True,
            "mode": "ema_tanh",
            "ema_decay": 0.99,
            "cap_multiplier": 3.0,
            "eps": 1.0e-8,
        },
        "pool": {"epoch_weighting": {"mode": "uniform", "alpha": 0.0, "floor": 0.0}},
        "seed": 0,
    }
    cfg.update(overrides)
    return cfg


def _regularizer(cfg=None, num_classes=2):
    pool = _FakePool()
    targets = _targets(pool.views, num_classes, dim=3 * 4 * 4)
    return NPRegularizer(cfg or _np_cfg(), pool, targets, num_classes, device="cpu")


def test_np_loss_is_differentiable_and_unbalanced_on_first_step():
    reg = _regularizer()
    images = torch.randn(4, 3, 4, 4, requires_grad=True)
    labels = torch.tensor([0, 0, 1, 1])
    loss = reg.loss(images, labels)
    assert loss.ndim == 0
    # First step: balance EMA not initialized yet, lambda=1 -> raw total.
    assert float(loss.detach()) == pytest.approx(reg._last_raw_total, abs=1e-5)
    loss.backward()
    assert images.grad is not None
    assert images.grad.shape == images.shape
    assert float(images.grad.abs().sum()) > 0.0


def test_finish_step_updates_ema_and_enables_balance():
    reg = _regularizer()
    raw = torch.tensor(2.0)
    # Balance is a no-op before the first finish_step.
    assert reg._balance(raw) is raw
    reg._last_raw_total = 4.0
    reg.finish_step(2.0)
    assert reg.np_ema_steps == 1
    assert reg.dm_ema == 1.0  # 2.0 / num_classes
    assert reg.np_ema == 2.0  # 4.0 / num_classes
    balanced = reg._balance(raw)
    expected = ema_tanh_balanced_loss(
        raw, dm_ema=1.0, np_ema=2.0, cap_multiplier=3.0, eps=1e-8
    )
    assert float(balanced) == float(expected)
    reg._last_raw_total = 8.0
    reg.finish_step(4.0)
    assert reg.np_ema_steps == 2
    assert abs(reg.dm_ema - (0.99 * 1.0 + 0.01 * 2.0)) < 1e-9
    assert abs(reg.np_ema - (0.99 * 2.0 + 0.01 * 4.0)) < 1e-9


def test_finish_step_noop_when_balance_disabled():
    cfg = _np_cfg(np_balance={"enabled": False})
    reg = _regularizer(cfg)
    reg._last_raw_total = 4.0
    reg.finish_step(2.0)
    assert reg.np_ema_steps == 0


def test_random_assignment_stream_is_separate_from_view_stream():
    reg = _regularizer(_np_cfg(seed=7))
    assert reg.view_generator.initial_seed() == 7
    assert reg.assignment_generator.initial_seed() == 7 + 7919
    other = _regularizer(_np_cfg(seed=7))
    images = torch.randn(4, 3, 4, 4)
    labels = torch.tensor([0, 0, 1, 1])
    assert float(reg.loss(images, labels)) == float(other.loss(images, labels))


def _dataset(seed: int) -> TensorDataset:
    generator = torch.Generator().manual_seed(seed)
    images = torch.rand(8, 3, 32, 32, generator=generator)
    labels = torch.tensor([0] * 4 + [1] * 4)
    dataset = TensorDataset(images, labels)
    dataset.targets = labels
    return dataset


def _base_cfg(np_section):
    cfg = {
        "dataset": "FAKE",
        "seed": 0,
        "ipc": 2,
        "model": "MLP",
        "init": "real",
        "image_momentum": 0.5,
        "official_loop": True,
        "outer_loop": 1,
        "student_lr": 0.01,
        "student_momentum": 0.0,
        "dsa_strategy": "color_crop_cutout_flip_scale_rotate",
        "dsa_pad": 4,
        "diffaug_impl": "official",
        "loss_reduction": "sum",
        "distill": {
            "iterations": 1,
            "image_lr": 0.1,
            "batch_real_per_class": 2,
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
    if np_section is not None:
        cfg["np"] = np_section
    return cfg


class _FakeNP:
    def __init__(self):
        self.calls = []
        self.finished = []

    def loss(self, images, labels):
        self.calls.append((tuple(images.shape), tuple(labels.shape)))
        return images.sum() * 0.0 + 1.0

    def finish_step(self, main_loss):
        self.finished.append(float(main_loss))


def test_dc_distill_wires_np_regularizer(tmp_path, monkeypatch):
    fake = _FakeNP()
    monkeypatch.setattr(
        "method.np_regularizer.build_np_regularizer", lambda *a, **k: fake
    )
    method = DC(_base_cfg({"enabled": True}), _dataset(1), _dataset(2), device="cpu")
    method.out_dir = tmp_path
    result = method.distill()
    # One NP call for the concatenated class-ordered synthetic set.
    assert fake.calls == [((4, 3, 32, 32), (4,))]
    assert len(fake.finished) == 1
    assert fake.finished[0] > 0.0
    assert result["images"].shape == (4, 3, 32, 32)
    with open(tmp_path / "history.json", encoding="utf-8") as file:
        assert len(json.load(file)) == 1


def test_dm_distill_wires_np_regularizer(tmp_path, monkeypatch):
    fake = _FakeNP()
    monkeypatch.setattr(
        "method.np_regularizer.build_np_regularizer", lambda *a, **k: fake
    )
    cfg = _base_cfg({"enabled": True})
    cfg["dsa"] = False
    method = DM(cfg, _dataset(1), _dataset(2), device="cpu")
    method.out_dir = tmp_path
    result = method.distill()
    assert fake.calls == [((4, 3, 32, 32), (4,))]
    assert len(fake.finished) == 1
    assert result["images"].shape == (4, 3, 32, 32)


def test_distillers_without_np_section_have_no_regularizer():
    assert DC(_base_cfg(None), _dataset(1), _dataset(2), device="cpu").np_reg is None
    assert DM(_base_cfg(None), _dataset(1), _dataset(2), device="cpu").np_reg is None


def test_ncfm_official_noaug_loop(tmp_path):
    from method.ncfm import NCFM
    from model.nets import get_net

    pool_root = tmp_path / "pool" / "CIFAR10"
    pool_root.mkdir(parents=True)
    state = get_net("ConvNet", 3, 2, (32, 32)).state_dict()
    for kind in ("init", "trained"):
        torch.save({"state_dict": state}, pool_root / f"premodel0_{kind}.pt")
    cfg = {
        "dataset": "CIFAR10",
        "seed": 0,
        "ipc": 1,
        "model": "ConvNet",
        "factor": 1,
        "decode_type": "single",
        "decoder_pad_value": 0.0,
        "batch_syn_max": 100000,
        "num_frequencies": 8,
        "loss_scale": 1.0,
        "amplitude_weight": 0.5,
        "phase_weight": 0.5,
        "dsa": False,
        "pool": {"arch": "ConvNet", "num_models": 1, "ckpt_dir": str(tmp_path / "pool")},
        "distill": {
            "iterations": 1,
            "image_lr": 0.001,
            "image_weight_decay": 0.0005,
            "batch_real_per_class": 2,
            "log_interval": 1,
        },
        "eval": {"epochs": 1},
        "dataset_info": {
            "channel": 3,
            "im_size": [32, 32],
            "num_classes": 2,
            "class_names": ["0", "1"],
            "mean": [0.0, 0.0, 0.0],
            "std": [1.0, 1.0, 1.0],
        },
    }
    method = NCFM(cfg, _dataset(1), _dataset(2), device="cpu")
    method.out_dir = tmp_path
    result = method.distill()
    assert result["images"].shape == (2, 3, 32, 32)
    assert result["info"]["augmentation"] == "none"
    assert result["info"]["official_model_pool"] == 1
