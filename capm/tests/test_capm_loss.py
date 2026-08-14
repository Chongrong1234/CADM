"""CAPM loss tests."""

import torch

from loss.capm import class_mean_loss, nearest_prototype_loss


def test_class_mean_loss_is_zero_at_target_mean():
    features = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    loss = class_mean_loss(features, torch.tensor([2.0, 3.0]))
    assert loss.item() == 0.0
    loss.backward()
    assert torch.equal(features.grad, torch.zeros_like(features))


def test_nearest_prototype_loss_uses_independent_nearest_centers():
    features = torch.tensor([[0.0, 0.0], [0.1, 0.0]])
    prototypes = torch.tensor([[0.0, 0.0], [10.0, 0.0]])
    loss = nearest_prototype_loss(features, prototypes)
    assert torch.isclose(loss, torch.tensor(0.005))


def test_nearest_prototype_loss_backpropagates_to_features():
    features = torch.tensor([[1.0, 0.0], [2.0, 0.0]], requires_grad=True)
    prototypes = torch.tensor([[0.0, 0.0], [5.0, 0.0]])
    loss = nearest_prototype_loss(features, prototypes)
    loss.backward()
    assert features.grad is not None
    assert features.grad.abs().sum() > 0
