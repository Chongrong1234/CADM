"""损失函数数值测试：分解恒等式、cosine_gram 不变性、l_match 零点、class_means 正确性。"""

import torch

from loss.cadm import class_means, center, cosine_gram, l_cadm, l_match
from loss.cf import cf_discrepancy

ATOL = 1e-5


def test_decomposition_identity():
    """Σ_a‖G_a−Ḡ_T‖² == pairwise + anchor（方差恒等式，atol=1e-5）。"""
    torch.manual_seed(0)
    C = 6
    # 不同嵌入维度，验证 G 与维度无关
    grams = [cosine_gram(torch.randn(C, d)) for d in (16, 32, 24, 8)]
    gram_consensus = cosine_gram(torch.randn(C, 20))
    loss, diag = l_cadm(grams, gram_consensus)
    assert torch.isclose(loss, diag["pairwise"] + diag["anchor"], atol=ATOL)
    assert diag["n_pairs"] == 6  # C(4,2)


def test_decomposition_identity_single_arch():
    """N=1 时 pairwise=0，anchor 即全部损失。"""
    torch.manual_seed(1)
    grams = [cosine_gram(torch.randn(5, 16))]
    consensus = cosine_gram(torch.randn(5, 16))
    loss, diag = l_cadm(grams, consensus)
    assert diag["pairwise"].item() == 0.0
    assert torch.isclose(loss, diag["anchor"], atol=ATOL)


def test_cosine_gram_invariance():
    """cosine_gram 对全局平移（center 消除）与正缩放（归一化消除）不变。"""
    torch.manual_seed(2)
    mu = torch.randn(7, 32)
    G = cosine_gram(mu)
    G_shift = cosine_gram(mu + torch.randn(32))   # 特征维上的全局平移
    G_scale = cosine_gram(mu * 3.7)               # 正缩放
    assert torch.allclose(G, G_shift, atol=ATOL)
    assert torch.allclose(G, G_scale, atol=ATOL)


def test_cosine_gram_eps_guard():
    """某类均值等于全局均值（center 后为零向量）时不产生 NaN。"""
    mu = torch.ones(4, 8)
    G = cosine_gram(mu)
    assert torch.isfinite(G).all()


def test_l_match_zero_when_equal():
    """S=T 时 L_match 为 0。"""
    torch.manual_seed(3)
    mus = [torch.randn(5, 8), torch.randn(5, 13)]
    loss = l_match(mus, [m.clone() for m in mus])
    assert loss.item() < 1e-12


def test_class_means():
    """类均值按 labels 正确分组，且保持对 feats 的梯度。"""
    feats = torch.tensor([[1.0, 2.0], [3.0, 4.0], [10.0, 0.0]], requires_grad=True)
    labels = torch.tensor([0, 0, 1])
    mu = class_means(feats, labels, 2)
    assert torch.allclose(mu, torch.tensor([[2.0, 3.0], [10.0, 0.0]]))
    mu.sum().backward()
    assert feats.grad is not None and torch.allclose(
        feats.grad, torch.tensor([[0.5, 0.5], [0.5, 0.5], [1.0, 1.0]]))


def test_center():
    """center 减去跨类全局均值：结果的类维均值为 0。"""
    mu = torch.randn(6, 10)
    nu = center(mu)
    assert torch.allclose(nu.mean(dim=0), torch.zeros(10), atol=1e-6)


def test_cf_discrepancy_is_finite_and_differentiable():
    real = torch.randn(8, 12)
    syn = torch.randn(5, 12, requires_grad=True)
    loss = cf_discrepancy(real, syn, num_freqs=16)
    assert torch.isfinite(loss)
    loss.backward()
    assert syn.grad is not None
    assert torch.isfinite(syn.grad).all()
