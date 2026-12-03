"""CAPM loss tests."""

import pytest
import torch

from loss.capm import (
    class_mean_loss,
    batched_greedy_prototype_loss,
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


def _greedy_prototype_loss_legacy(
    features: torch.Tensor,
    prototypes: torch.Tensor,
) -> torch.Tensor:
    """向量化前的参照实现：argsort + CPU Python 循环，作为数值语义基准。"""
    feature_dim = max(1, int(features.shape[-1]))
    distances = torch.cdist(features, prototypes).square() / feature_dim
    num_items = int(features.shape[0])
    assigned_rows: set[int] = set()
    assigned_cols: set[int] = set()
    row_indices: list[int] = []
    col_indices: list[int] = []
    flat_order = torch.argsort(distances.detach().flatten()).cpu().tolist()
    for flat_index in flat_order:
        row = int(flat_index // num_items)
        col = int(flat_index % num_items)
        if row in assigned_rows or col in assigned_cols:
            continue
        assigned_rows.add(row)
        assigned_cols.add(col)
        row_indices.append(row)
        col_indices.append(col)
        if len(row_indices) == num_items:
            break
    rows = torch.as_tensor(row_indices, dtype=torch.long, device=features.device)
    cols = torch.as_tensor(col_indices, dtype=torch.long, device=features.device)
    return distances[rows, cols].mean()


@pytest.mark.parametrize("num_items,feature_dim", [(1, 3), (2, 5), (10, 7), (17, 4)])
def test_greedy_prototype_loss_matches_legacy_reference(num_items, feature_dim):
    """On-device masked-argmin 选择必须与旧 argsort+CPU 循环逐对一致（含梯度）。"""
    generator = torch.Generator().manual_seed(num_items * 100 + feature_dim)
    prototypes = torch.randn(num_items, feature_dim, generator=generator)
    features = torch.randn(num_items, feature_dim, generator=generator)
    reference_features = features.detach().clone().requires_grad_(True)
    new_features = features.detach().clone().requires_grad_(True)

    reference_loss = _greedy_prototype_loss_legacy(reference_features, prototypes)
    new_loss = greedy_prototype_loss(new_features, prototypes)
    assert torch.equal(new_loss, reference_loss)

    reference_loss.backward()
    new_loss.backward()
    assert torch.equal(new_features.grad, reference_features.grad)


def test_greedy_prototype_loss_tie_rows_keep_loss_value():
    """重复行造成的平局可以改变配对身份，但选出的距离多重集合不变。"""
    prototypes = torch.tensor([[0.9, 0.0], [0.0, 1.0], [2.0, 2.0]])
    features = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    torch.testing.assert_close(
        greedy_prototype_loss(features, prototypes),
        _greedy_prototype_loss_legacy(features, prototypes),
    )


@pytest.mark.parametrize(
    "num_classes,num_items,feature_dim", [(1, 1, 3), (3, 2, 5), (10, 10, 7), (4, 17, 4)]
)
def test_batched_greedy_matches_per_class_bitwise(num_classes, num_items, feature_dim):
    """跨类共享选择循环必须与逐类 greedy_prototype_loss 逐位一致（含梯度）。"""
    generator = torch.Generator().manual_seed(num_classes * 1000 + num_items * 10 + feature_dim)
    features_list: list[torch.Tensor] = []
    reference_features_list: list[torch.Tensor] = []
    prototypes_list: list[torch.Tensor] = []
    for _ in range(num_classes):
        prototypes = torch.randn(num_items, feature_dim, generator=generator)
        features = torch.randn(num_items, feature_dim, generator=generator)
        prototypes_list.append(prototypes)
        features_list.append(features.requires_grad_(True))
        reference_features_list.append(features.detach().clone().requires_grad_(True))

    batched = batched_greedy_prototype_loss(features_list, prototypes_list)
    reference = torch.stack(
        [
            greedy_prototype_loss(features, prototypes)
            for features, prototypes in zip(reference_features_list, prototypes_list)
        ]
    )
    assert torch.equal(batched, reference)

    batched.sum().backward()
    reference.sum().backward()
    for features, reference_features in zip(features_list, reference_features_list):
        assert torch.equal(features.grad, reference_features.grad)


def test_batched_greedy_rejects_mismatched_counts():
    with pytest.raises(ValueError, match="same number"):
        batched_greedy_prototype_loss([torch.randn(2, 3)], [torch.randn(1, 3)])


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
