"""CAPM loss tests."""

import pytest
import torch

from loss.capm import (
    class_mean_loss,
    ema_tanh_balanced_loss,
    greedy_prototype_loss,
    nearest_prototype_loss,
    random_prototype_loss,
    soft_weighted_prototype_loss,
)


def test_class_mean_loss_is_zero_at_target_mean():
    features = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    loss = class_mean_loss(features, torch.tensor([2.0, 3.0]))
    assert loss.item() == 0.0
    loss.backward()
    assert torch.equal(features.grad, torch.zeros_like(features))


def test_nearest_prototype_loss_allows_many_to_one_matching():
    features = torch.tensor([[0.0, 0.0], [0.1, 0.0]])
    prototypes = torch.tensor([[0.0, 0.0], [10.0, 0.0]])
    loss = nearest_prototype_loss(features, prototypes)
    assert torch.isclose(loss, torch.tensor(0.0025))


def test_greedy_prototype_loss_uses_unique_matching():
    features = torch.tensor([[0.0, 0.0], [0.1, 0.0]])
    prototypes = torch.tensor([[0.0, 0.0], [10.0, 0.0]])
    loss = greedy_prototype_loss(features, prototypes)
    assert torch.isclose(loss, torch.tensor(24.5025))


def test_greedy_prototype_loss_is_greedy_not_hungarian():
    features = torch.tensor([[0.1, 0.0], [0.0, 10.0]])
    prototypes = torch.tensor([[0.0, 0.0], [1.0, 0.0]])
    loss = greedy_prototype_loss(features, prototypes)
    assert torch.isclose(loss, torch.tensor(25.2525))


def test_capm_losses_are_feature_dimension_normalized():
    features = torch.tensor([[2.0, 0.0], [2.0, 0.0]])
    target = torch.tensor([0.0, 0.0])
    assert torch.isclose(class_mean_loss(features, target), torch.tensor(2.0))

    prototypes = torch.tensor([[0.0, 0.0], [0.0, 0.0]])
    assert torch.isclose(nearest_prototype_loss(features, prototypes), torch.tensor(2.0))
    assert torch.isclose(greedy_prototype_loss(features, prototypes), torch.tensor(2.0))


def test_nearest_prototype_loss_backpropagates_to_features():
    features = torch.tensor([[1.0, 0.0], [2.0, 0.0]], requires_grad=True)
    prototypes = torch.tensor([[0.0, 0.0], [5.0, 0.0]])
    loss = nearest_prototype_loss(features, prototypes)
    loss.backward()
    assert features.grad is not None
    assert features.grad.abs().sum() > 0


def test_greedy_prototype_loss_requires_equal_counts():
    features = torch.tensor([[1.0, 0.0], [2.0, 0.0]])
    prototypes = torch.tensor([[0.0, 0.0]])
    with pytest.raises(ValueError, match="same number"):
        greedy_prototype_loss(features, prototypes)


def test_soft_weighted_prototype_loss_accepts_nonuniform_masses_and_backpropagates():
    features = torch.tensor(
        [[0.0, 0.0], [0.2, 0.0]],
        requires_grad=True,
    )
    prototypes = torch.tensor([[0.0, 0.0], [4.0, 0.0]])
    weights = torch.tensor([0.75, 0.25])
    loss = soft_weighted_prototype_loss(
        features,
        prototypes,
        weights,
        entropic_regularization=0.5,
        iterations=30,
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert features.grad is not None
    assert features.grad.abs().sum() > 0


def test_soft_weighted_prototype_loss_rejects_invalid_weights():
    with pytest.raises(ValueError, match="one entry per prototype"):
        soft_weighted_prototype_loss(
            torch.zeros(2, 3),
            torch.zeros(2, 3),
            torch.ones(1),
        )


def test_random_prototype_loss_is_seeded_reproducible_and_backpropagates():
    features = torch.tensor([[1.0, 0.0], [2.0, 0.0]], requires_grad=True)
    prototypes = torch.tensor([[0.0, 0.0], [5.0, 0.0]])
    loss_a = random_prototype_loss(
        features, prototypes, generator=torch.Generator().manual_seed(0)
    )
    loss_b = random_prototype_loss(
        features.detach(), prototypes, generator=torch.Generator().manual_seed(0)
    )
    assert torch.isclose(loss_a, loss_b)
    loss_a.backward()
    assert features.grad is not None
    assert features.grad.abs().sum() > 0


def test_random_prototype_loss_is_feature_dimension_normalized():
    features = torch.tensor([[2.0, 0.0], [2.0, 0.0]])
    prototypes = torch.tensor([[0.0, 0.0], [0.0, 0.0]])
    loss = random_prototype_loss(
        features, prototypes, generator=torch.Generator().manual_seed(0)
    )
    assert torch.isclose(loss, torch.tensor(2.0))


def test_ema_tanh_balanced_loss_caps_np_outliers_and_keeps_gradients():
    raw = torch.tensor(1.0, requires_grad=True)
    balanced = ema_tanh_balanced_loss(
        raw,
        dm_ema=0.02,
        np_ema=0.10,
        cap_multiplier=3.0,
    )
    assert 0.0 < balanced.item() <= 0.06
    balanced.backward()
    assert raw.grad is not None
    assert raw.grad.item() > 0.0
