"""Regression tests for the released DM sampling and loss contract."""

import torch
import pytest
from torch import nn
from torch.utils.data import TensorDataset

from method.common import real_batch_per_class
from method.dm_core import classwise_mean_matching_loss
from method.distribution_matching import DM
from utils import evaluate


class _IndexedDataset:
    def __init__(self):
        self.targets = torch.tensor([0] * 8 + [1] * 8)
        self.images = torch.arange(16, dtype=torch.float32).reshape(16, 1, 1, 1)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return self.images[index], int(self.targets[index])


def test_official_dm_real_batches_are_sampled_without_replacement():
    dataset = _IndexedDataset()
    batches = real_batch_per_class(
        dataset,
        num_classes=2,
        batch_size=6,
        generator=torch.Generator().manual_seed(7),
        use_cache=False,
        replacement=False,
    )

    for values in batches.values():
        assert values.flatten().unique().numel() == 6


def test_without_replacement_fails_when_class_is_too_small():
    dataset = _IndexedDataset()
    try:
        real_batch_per_class(
            dataset,
            num_classes=2,
            batch_size=9,
            generator=torch.Generator().manual_seed(7),
            use_cache=False,
            replacement=False,
        )
    except ValueError as exc:
        assert "batch_size <= class size" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected strict without-replacement sampling to fail")


def test_dm_loss_sums_embedding_dimensions():
    real = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    synthetic = torch.tensor([[0.0, 1.0], [2.0, 1.0]])
    expected = ((real.mean(0) - synthetic.mean(0)) ** 2).sum()
    torch.testing.assert_close(DM.feature_loss(real, synthetic), expected)


def test_shared_dm_core_uses_one_siamese_view_and_only_synthetic_has_gradient():
    real = torch.tensor([[1.0, 2.0]], requires_grad=True)
    synthetic = torch.tensor([[3.0, 5.0]], requires_grad=True)

    def augment_pair(real_images, synthetic_images):
        # Deliberately return visibly transformed tensors so the caller can
        # verify the exact synthetic view handed back to its auxiliary loss.
        return real_images + 10.0, synthetic_images + 20.0

    class IdentityNet(nn.Module):
        def forward(self, values):
            return values

    loss, synthetic_view = classwise_mean_matching_loss(
        IdentityNet(),
        real,
        synthetic,
        augment_pair=augment_pair,
        embed=lambda net, values: net(values),
    )
    torch.testing.assert_close(synthetic_view, synthetic + 20.0)
    torch.testing.assert_close(loss, torch.tensor(313.0))
    loss.backward()
    assert real.grad is None
    torch.testing.assert_close(synthetic.grad, torch.tensor([[24.0, 26.0]]))


def test_dm_official_evaluator_uses_1001_style_epochs_and_resets_sgd(monkeypatch):
    train_calls = []
    test_calls = []

    def fake_train(
        net, loader, criterion, optimizer, scheduler, device, epoch, print_freq, **kwargs
    ):
        train_calls.append((epoch, optimizer, optimizer.param_groups[0]["lr"]))
        return {"loss": 0.0, "top1": 0.0}

    def fake_test(net, loader, criterion, device, epoch, print_freq, **kwargs):
        test_calls.append(epoch)
        return {"loss": 0.0, "top1": 50.0}

    monkeypatch.setattr(evaluate, "_train_epoch", fake_train)
    monkeypatch.setattr(evaluate, "_test_epoch", fake_test)
    dataset = TensorDataset(torch.zeros(2, 1), torch.zeros(2, dtype=torch.long))

    accuracy = evaluate.train_net(
        nn.Linear(1, 1),
        dataset,
        dataset,
        epochs=4,
        batch_size=2,
        lr=0.1,
        momentum=0.9,
        weight_decay=0.0,
        nesterov=False,
        min_lr=0.0,
        device="cpu",
        print_freq=0,
        num_workers=0,
        scheduler_type="dm_official",
        test_interval=4,
    )

    assert [epoch for epoch, _, _ in train_calls] == [0, 1, 2, 3, 4]
    first_optimizer = train_calls[0][1]
    assert all(call[1] is first_optimizer for call in train_calls[:4])
    assert train_calls[4][1] is not first_optimizer
    assert [call[2] for call in train_calls] == pytest.approx(
        [0.1, 0.1, 0.1, 0.1, 0.01]
    )
    assert test_calls == [4]
    assert accuracy == 50.0


def test_random_dm_network_is_kept_in_official_train_mode(monkeypatch):
    class TinyNet(nn.Module):
        def forward(self, values):
            return values

    monkeypatch.setattr(
        "method.distribution_matching.get_net",
        lambda *args, **kwargs: TinyNet(),
    )
    instance = object.__new__(DM)
    instance.cfg = {"model": "ConvNet3IN"}
    instance.channel = 1
    instance.num_classes = 2
    instance.im_size = (1, 1)
    instance.device = "cpu"
    net = instance._new_network()
    assert net.training is True
    assert all(not parameter.requires_grad for parameter in net.parameters())
