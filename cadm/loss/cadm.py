"""CADM-specific loss terms: L = L_match + lambda * L_cadm.

关系矩阵 G = cosine_gram(center(μ))：先减去跨类全局均值，再归一化取外积，
C×C 大小与嵌入维度无关，是跨架构唯一可公度的对象。
"""

from typing import Dict, List, Sequence, Tuple

import torch

_EPS = 1e-8


def class_means(feats: torch.Tensor, labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    """类条件均值 μ_c：[B, d] + [B] → [C, d]，对 feats 保持梯度。"""
    d = feats.shape[1]
    sums = feats.new_zeros(num_classes, d).index_add(0, labels, feats)
    counts = torch.bincount(labels, minlength=num_classes).clamp(min=1).unsqueeze(1).to(feats.dtype)
    return sums / counts


def center(mu: torch.Tensor) -> torch.Tensor:
    """中心化：减去跨类全局均值（对类维取均值）。"""
    return mu - mu.mean(dim=0, keepdim=True)


def cosine_gram(mu: torch.Tensor, eps: float = _EPS) -> torch.Tensor:
    """ν=center(μ) 归一化后的外积，[C, d] → [C, C]，含 eps 保护。"""
    nu = center(mu)
    nu = nu / nu.norm(dim=1, keepdim=True).clamp(min=eps)
    return nu @ nu.T


def l_match(mu_syn: Sequence[torch.Tensor], mu_real: Sequence[torch.Tensor]) -> torch.Tensor:
    """一阶矩匹配：Σ_a Σ_c ‖μ_a(S_c) − μ_a(T_c)‖² / d_a（逐视角、原生空间、不可跨架构平均）。"""
    if len(mu_syn) != len(mu_real):
        raise ValueError("mu_syn 与 mu_real 长度不一致")
    terms = [((ms - mt) ** 2).sum() / ms.shape[1] for ms, mt in zip(mu_syn, mu_real)]
    return torch.stack(terms).sum()


def l_cadm(grams_syn: Sequence[torch.Tensor], gram_consensus_real: torch.Tensor
           ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """跨架构项：Σ_a ‖G_a(S) − Ḡ(T)‖_F²（同一阶段、N 个采样架构）。

    返回 (loss, 诊断 dict)。诊断免费给出精确分解（方差恒等式）：
        loss = pairwise + anchor
        pairwise = (1/N) Σ_{a<b} ‖G_a − G_b‖_F²   （显式逐对一致 / 跨架构方差）
        anchor   = N ‖Ḡ_S − Ḡ_T‖_F²               （共识锚，防坍缩）
    诊断项为 detach 数值，仅用于日志。
    """
    N = len(grams_syn)
    if N == 0:
        raise ValueError("grams_syn 至少需要一个元素")
    Gs = torch.stack(grams_syn)  # [N, C, C]
    loss = ((Gs - gram_consensus_real) ** 2).sum()
    with torch.no_grad():
        pair_sum = grams_syn[0].new_zeros(())
        n_pairs = 0
        for i in range(N):
            for j in range(i + 1, N):
                pair_sum = pair_sum + ((Gs[i] - Gs[j]) ** 2).sum()
                n_pairs += 1
        pairwise = pair_sum / N
        anchor = N * ((Gs.mean(dim=0) - gram_consensus_real) ** 2).sum()
    diagnostics = {
        "pairwise": pairwise.detach(),
        "anchor": anchor.detach(),
        "n_pairs": n_pairs,
    }
    return loss, diagnostics
