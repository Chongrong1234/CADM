"""Regression tests for WMDD, OPTICAL, and DANCE-specific mechanics."""

from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import TensorDataset

from loss.optimal_transport import optical_dm_loss, sinkhorn_contribution
from method.cafe import _forward_features
from method.dance import DANCEModelPool
from method.datadam import _record_relu_features
from method.iid import _embedding_and_local_features
from method.optical import OPTICALDistiller
from method.wmdd import (BatchNormInputCollector, BatchNormTarget, WMDDDistiller)
from model.nets import get_net


def _dataset() -> TensorDataset:
    torch.manual_seed(31)
    images = torch.randn(12, 3, 32, 32)
    labels = torch.tensor([0] * 6 + [1] * 6)
    dataset = TensorDataset(images, labels)
    dataset.targets = labels
    return dataset


def _dataset_info() -> dict:
    return {
        "channel": 3,
        "im_size": [32, 32],
        "num_classes": 2,
        "class_names": ["zero", "one"],
    }


def test_sinkhorn_contribution_has_optical_marginals_and_image_gradient():
    cost = torch.tensor([[0.2, 0.8], [0.4, 0.1], [0.7, 0.3]])
    plan = sinkhorn_contribution(cost, entropic_regularization=0.8, iterations=20)
    assert torch.allclose(plan.sum(dim=1), torch.full((3,), 2.0), atol=1e-5)
    assert torch.allclose(plan.sum(dim=0), torch.full((2,), 3.0), atol=1e-5)

    real = torch.randn(4, 5)
    synthetic = torch.randn(2, 5, requires_grad=True)
    loss, _ = optical_dm_loss(
        real,
        synthetic,
        kernel_variances=[0.1, 1.0, 5.0],
        entropic_regularization=0.8,
        sinkhorn_iterations=10,
    )
    loss.backward()
    assert synthetic.grad is not None
    assert torch.isfinite(synthetic.grad).all()


def test_optical_smoke(tmp_path):
    cfg = {
        "dataset": "Tiny",
        "seed": 3,
        "ipc": 2,
        "model": "MLP",
        "kernel_variances": [0.1, 1.0, 5.0],
        "entropic_regularization": 0.8333333333,
        "sinkhorn_iterations": 5,
        "distill": {
            "iterations": 2,
            "image_lr": 0.1,
            "image_momentum": 0.5,
            "batch_real_per_class": 4,
            "log_interval": 1,
        },
        "paths": {"results_dir": str(tmp_path / "results")},
        "dataset_info": _dataset_info(),
    }
    output = OPTICALDistiller(cfg, _dataset(), None, "cpu").run()
    artifact = torch.load(output / "artifact.pt", weights_only=True)
    assert artifact["images"].shape == (4, 3, 32, 32)
    assert artifact["labels"].tolist() == [0, 0, 1, 1]


def test_wmdd_smoke_uses_explicit_teacher_checkpoint(tmp_path):
    checkpoint_root = tmp_path / "embedders" / "Tiny"
    checkpoint_root.mkdir(parents=True)
    torch.manual_seed(37)
    teacher = get_net("MLP", channel=3, num_classes=2, im_size=(32, 32))
    torch.save({"state_dict": teacher.state_dict()}, checkpoint_root / "MLP_epoch1.pt")
    cfg = {
        "dataset": "Tiny",
        "seed": 5,
        "ipc": 2,
        "model": "MLP",
        "barycenter_weight": 1.0,
        "batchnorm_weight": 0.0,
        "classification_weight": 1.0,
        "teacher": {
            "checkpoint_dir": str(tmp_path / "embedders"),
            "checkpoint_epoch": 1,
            "feature_batch_size": 3,
            "barycenter_iterations": 3,
        },
        "distill": {
            "iterations": 2,
            "image_lr": 0.05,
            "adam_betas": [0.5, 0.9],
            "log_interval": 1,
        },
        "paths": {"results_dir": str(tmp_path / "results")},
        "dataset_info": _dataset_info(),
    }
    cfg["batchnorm_weight"] = 0.01
    with pytest.raises(ValueError, match="has no BatchNorm2d"):
        WMDDDistiller(cfg, _dataset(), None, "cpu")

    cfg["batchnorm_weight"] = 0.0
    output = WMDDDistiller(cfg, _dataset(), None, "cpu").run()
    artifact = torch.load(output / "artifact.pt", weights_only=True)
    assert artifact["images"].shape == (4, 3, 32, 32)
    assert artifact["labels"].tolist() == [0, 0, 1, 1]


def test_architecture_specific_baselines_reject_incompatible_feature_extractors():
    net = get_net("MLP", channel=3, num_classes=2, im_size=(32, 32))
    images = torch.randn(2, 3, 32, 32)

    with pytest.raises(ValueError, match="convolution blocks ending in average pooling"):
        _forward_features(net, images)
    with pytest.raises(ValueError, match="convolutional embedding network"):
        _embedding_and_local_features(net, images)
    with pytest.raises(ValueError, match="exposes convolutional features"):
        with _record_relu_features(net):
            pass


def test_dance_model_pool_requires_at_least_one_model_pair(tmp_path):
    with pytest.raises(ValueError, match="num_models must be positive"):
        DANCEModelPool(str(tmp_path), 0, "MLP", 3, 2, (32, 32), "cpu")


def test_wmdd_batchnorm_collector_keeps_synthetic_gradient():
    net = nn.Sequential(nn.BatchNorm2d(3)).eval()
    collector = BatchNormInputCollector(net)
    images = torch.randn(2, 3, 4, 4, requires_grad=True)
    try:
        net(images)
        activation = collector.values[0]
        target = BatchNormTarget(
            activation.detach().mean(dim=(0, 2, 3)),
            activation.detach().var(dim=(0, 2, 3), unbiased=False),
        )
        loss = WMDDDistiller._batchnorm_loss([activation], [target], images)
        loss.backward()
    finally:
        collector.close()
    assert images.grad is not None
    assert torch.equal(images.grad, torch.zeros_like(images))


def test_dance_model_pool_interpolates_checkpoint_states(tmp_path):
    root = Path(tmp_path)
    torch.manual_seed(41)
    net = get_net("MLP", channel=3, num_classes=2, im_size=(32, 32))
    initial = net.state_dict()
    trained = {
        name: value + 0.25 if value.is_floating_point() else value
        for name, value in initial.items()
    }
    torch.save({"state_dict": initial}, root / "premodel0_init.pt")
    torch.save({"state_dict": trained}, root / "premodel0_trained.pt")

    pool = DANCEModelPool(str(root), 1, "MLP", 3, 2, (32, 32), "cpu")
    interval, final, index, alpha = pool.sample(torch.Generator().manual_seed(7))
    name = next(name for name, value in initial.items() if value.is_floating_point())
    expected = alpha * initial[name] + (1.0 - alpha) * trained[name]
    assert index == 0
    assert torch.allclose(interval.state_dict()[name], expected)
    assert torch.allclose(final.state_dict()[name], trained[name])
