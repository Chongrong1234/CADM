"""Losses for Cross-Architecture Prototype Matching."""

import torch
import torch.nn.functional as F


def class_mean_loss(features: torch.Tensor, target_mean: torch.Tensor) -> torch.Tensor:
    # Average over feature dimensions so views with larger embeddings do not
    # dominate cross-architecture training solely by dimensionality.
    return (features.mean(dim=0) - target_mean).square().mean()


def ema_tanh_balanced_loss(
    raw_loss: torch.Tensor,
    dm_ema: float,
    np_ema: float,
    cap_multiplier: float,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Scale an auxiliary loss to the DM EMA and softly cap extreme outliers."""
    if cap_multiplier <= 0:
        raise ValueError("cap_multiplier must be positive")
    if dm_ema <= 0 or np_ema <= 0:
        return raw_loss

    dm_scale = raw_loss.new_tensor(float(dm_ema))
    np_scale = raw_loss.new_tensor(float(np_ema))
    return dm_scale * cap_multiplier * torch.tanh(
        raw_loss / (cap_multiplier * np_scale + eps)
    )


def nearest_prototype_loss(
    features: torch.Tensor,
    prototypes: torch.Tensor,
) -> torch.Tensor:
    # Each synthetic feature independently selects its nearest real prototype.
    # This can collapse multiple synthetic images onto the same prototype.
    if prototypes.shape[0] == 0:
        raise ValueError("nearest prototype loss requires at least one prototype")
    feature_dim = max(1, int(features.shape[-1]))
    distances = torch.cdist(features, prototypes).square() / feature_dim
    return distances.min(dim=1).values.mean()


def greedy_prototype_loss(
    features: torch.Tensor,
    prototypes: torch.Tensor,
) -> torch.Tensor:
    # Dynamic one-to-one matching inside the current view/class only. This
    # prevents multiple synthetic images from collapsing onto the same prototype
    # without persistent assignments across architectures or iterations.
    #
    # The greedy selection runs entirely on device: repeatedly take the global
    # minimum of the masked cost matrix, then mask out the chosen row/column —
    # no GPU→CPU sync and no Python element loop.  For distinct distances the
    # selection is identical to the previous argsort + CPU-loop implementation;
    # ties (identical rows, e.g. duplicated cluster-init images) may resolve
    # differently, but the multiset of selected distances — and therefore the
    # loss value — is tie-invariant.
    if features.shape[0] != prototypes.shape[0]:
        raise ValueError(
            "greedy prototype matching requires the same number of synthetic "
            f"features and prototypes, got {features.shape[0]} and {prototypes.shape[0]}"
        )
    feature_dim = max(1, int(features.shape[-1]))
    distances = torch.cdist(features, prototypes).square() / feature_dim
    num_items = int(features.shape[0])
    masked = distances.detach().clone()
    blocked = torch.finfo(masked.dtype).max
    row_indices: list[torch.Tensor] = []
    col_indices: list[torch.Tensor] = []
    for _ in range(num_items):
        flat_index = masked.argmin()
        row = flat_index.div(num_items, rounding_mode="floor")
        col = flat_index.remainder(num_items)
        row_indices.append(row)
        col_indices.append(col)
        masked[row] = blocked
        masked[:, col] = blocked
    rows = torch.stack(row_indices)
    cols = torch.stack(col_indices)
    return distances[rows, cols].mean()


def batched_greedy_prototype_loss(
    features_list: list[torch.Tensor],
    prototypes_list: list[torch.Tensor],
) -> torch.Tensor:
    """Per-class greedy prototype losses with a single shared selection loop.

    每个 (features, prototypes) 对的代价矩阵仍用与 greedy_prototype_loss 完全
    相同的 2-D cdist 逐类计算；跨类合并的只有 masked-argmin 选择循环（纯整数
    argmin/div/remainder 与 masked 写入，无浮点重结合、无 GPU→CPU 同步）以及
    最后的 gather+mean。返回 [num_pairs]，与逐类调用 greedy_prototype_loss
    再 stack 的结果一致；平局时配对身份可能不同，但选出的距离多重集合不变
    （与 greedy_prototype_loss 的平局性质相同）。所有对的行数必须一致。
    """
    if len(features_list) == 0:
        raise ValueError("batched greedy prototype matching requires at least one class")
    if len(features_list) != len(prototypes_list):
        raise ValueError(
            "features/prototypes lists must have the same length, got "
            f"{len(features_list)} and {len(prototypes_list)}"
        )
    costs: list[torch.Tensor] = []
    for features, prototypes in zip(features_list, prototypes_list):
        if features.shape[0] != prototypes.shape[0]:
            raise ValueError(
                "greedy prototype matching requires the same number of synthetic "
                f"features and prototypes, got {features.shape[0]} and {prototypes.shape[0]}"
            )
        feature_dim = max(1, int(features.shape[-1]))
        costs.append(torch.cdist(features, prototypes).square() / feature_dim)
    distances = torch.stack(costs)
    num_pairs = int(distances.shape[0])
    num_items = int(distances.shape[1])
    masked = distances.detach().clone()
    blocked = torch.finfo(masked.dtype).max
    pair_index = torch.arange(num_pairs, device=distances.device)
    row_indices: list[torch.Tensor] = []
    col_indices: list[torch.Tensor] = []
    for _ in range(num_items):
        flat_index = masked.flatten(1).argmin(dim=1)
        row = flat_index.div(num_items, rounding_mode="floor")
        col = flat_index.remainder(num_items)
        row_indices.append(row)
        col_indices.append(col)
        masked[pair_index, row] = blocked
        masked[pair_index, :, col] = blocked
    rows = torch.stack(row_indices, dim=1)
    cols = torch.stack(col_indices, dim=1)
    return distances[pair_index.unsqueeze(1), rows, cols].mean(dim=1)


def random_prototype_loss(
    features: torch.Tensor,
    prototypes: torch.Tensor,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Random synthetic-to-centroid assignment without one-to-one matching.

    Control for the matching strategy: every synthetic feature is assigned a
    uniformly sampled class centroid (with replacement), so multiple synthetic
    points may share a centroid and some centroids may receive none.  The
    assignment is re-sampled on every call.
    """
    if prototypes.shape[0] == 0:
        raise ValueError("random prototype loss requires at least one prototype")
    feature_dim = max(1, int(features.shape[-1]))
    assignment = torch.randint(
        prototypes.shape[0],
        (features.shape[0],),
        generator=generator,
    ).to(device=features.device)
    selected = prototypes[assignment]
    return (features - selected).square().sum(dim=-1).mean() / feature_dim


def soft_weighted_prototype_loss(
    features: torch.Tensor,
    prototypes: torch.Tensor,
    prototype_weights: torch.Tensor,
    entropic_regularization: float = 0.5,
    iterations: int = 50,
) -> torch.Tensor:
    """Soft OT matching with non-uniform real prototype masses.

    Synthetic points carry uniform mass, while each real K-means center carries
    the mass of its assigned real samples.  Unlike greedy matching, a center
    with larger real mass can receive transport from multiple synthetic points.
    The log-domain Sinkhorn iterations keep the small IPC transport problem
    stable under AMP and preserve gradients through the feature-side cost.
    """
    if features.ndim != 2 or prototypes.ndim != 2:
        raise ValueError("features and prototypes must be two-dimensional")
    if features.shape[1] != prototypes.shape[1]:
        raise ValueError("features and prototypes must have the same dimension")
    if features.shape[0] == 0 or prototypes.shape[0] == 0:
        raise ValueError("features and prototypes must be non-empty")
    if prototype_weights.shape != (prototypes.shape[0],):
        raise ValueError(
            "prototype_weights must have one entry per prototype, got "
            f"{tuple(prototype_weights.shape)} for {prototypes.shape[0]} prototypes"
        )
    if entropic_regularization <= 0:
        raise ValueError("entropic_regularization must be positive")
    if iterations <= 0:
        raise ValueError("Sinkhorn iterations must be positive")

    # Keep the transport numerics in fp32 while retaining the gradient path
    # from the cost back to the synthetic features under CUDA autocast.
    feature_values = features.float()
    prototype_values = prototypes.detach().float()
    feature_dim = max(1, int(features.shape[-1]))
    cost = torch.cdist(feature_values, prototype_values).square() / feature_dim

    row_count = int(features.shape[0])
    col_count = int(prototypes.shape[0])
    row_log_mass = cost.new_zeros(row_count) - cost.new_tensor(float(row_count)).log()
    weights = prototype_weights.detach().to(device=cost.device, dtype=cost.dtype)
    weights = weights.clamp_min(torch.finfo(cost.dtype).eps)
    weights = weights / weights.sum()
    col_log_mass = weights.log()
    log_kernel = -cost / float(entropic_regularization)
    log_row_scaling = cost.new_zeros(row_count)
    log_col_scaling = cost.new_zeros(col_count)
    for _ in range(int(iterations)):
        log_row_scaling = row_log_mass - torch.logsumexp(
            log_kernel + log_col_scaling.unsqueeze(0), dim=1
        )
        log_col_scaling = col_log_mass - torch.logsumexp(
            log_kernel + log_row_scaling.unsqueeze(1), dim=0
        )

    transport = torch.exp(
        log_row_scaling.unsqueeze(1)
        + log_kernel
        + log_col_scaling.unsqueeze(0)
    )
    return (transport * cost).sum()


MATCHING_MODES = ("greedy", "nearest", "random", "soft_ot")


def prototype_matching_loss(
    matching: str,
    features: torch.Tensor,
    prototypes: torch.Tensor,
    prototype_weights: torch.Tensor | None = None,
    *,
    generator: torch.Generator | None = None,
    ot_epsilon: float = 0.5,
    ot_iterations: int = 50,
) -> torch.Tensor:
    """Dispatch to the prototype loss selected by ``matching``.

    Shared by CAPMDistiller and NPRegularizer so every call site applies the
    same matching semantics.  ``prototype_weights`` is only used by soft_ot
    and defaults to uniform masses there.
    """
    if matching == "greedy":
        return greedy_prototype_loss(features, prototypes)
    if matching == "nearest":
        return nearest_prototype_loss(features, prototypes)
    if matching == "random":
        return random_prototype_loss(features, prototypes, generator=generator)
    if matching == "soft_ot":
        if prototype_weights is None:
            prototype_weights = torch.ones(
                prototypes.shape[0], dtype=prototypes.dtype, device=prototypes.device
            )
        return soft_weighted_prototype_loss(
            features,
            prototypes,
            prototype_weights,
            entropic_regularization=ot_epsilon,
            iterations=ot_iterations,
        )
    raise ValueError(
        f"unknown prototype matching {matching!r}; expected one of {MATCHING_MODES}"
    )


def classification_ce_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Standard cross-entropy on the sampled view's classifier logits."""
    return F.cross_entropy(logits, labels)


def classification_cos_margin_loss(
    features: torch.Tensor,
    fc_weight: torch.Tensor,
    labels: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    """Cosine-margin discrimination against the classifier's class centroids.

    Each row of ``fc_weight`` is the classification centroid of one class in the
    view's penultimate feature space.  The per-sample penalty is
    ``relu(margin + max_{c != y} cos(f, w_c) - cos(f, w_y))``: zero once the
    true-class centroid leads every other centroid by at least ``margin``.
    """
    if margin <= 0:
        raise ValueError("margin must be positive")
    cosine = F.linear(F.normalize(features, dim=-1), F.normalize(fc_weight, dim=-1))
    true_cosine = cosine.gather(1, labels.view(-1, 1)).squeeze(1)
    true_mask = torch.zeros_like(cosine, dtype=torch.bool)
    true_mask.scatter_(1, labels.view(-1, 1), True)
    hardest_negative = cosine.masked_fill(true_mask, float("-inf")).max(dim=1).values
    return torch.relu(margin + hardest_negative - true_cosine).mean()


def relational_gram_loss(
    features_a: torch.Tensor,
    features_b: torch.Tensor,
) -> torch.Tensor:
    """Cross-view relational consistency via Gram-matrix alignment.

    Each [N, d] feature block is L2-normalized row-wise and reduced to its
    [N, N] cosine-similarity Gram matrix; the loss is the mean squared
    difference between the two views' Gram matrices.  Embedding dims may
    differ across views; the sample count N must match and be non-zero.
    """
    if features_a.ndim != 2 or features_b.ndim != 2:
        raise ValueError("relational gram loss requires two-dimensional features")
    if features_a.shape[0] != features_b.shape[0]:
        raise ValueError(
            "relational gram loss requires the same number of samples, got "
            f"{features_a.shape[0]} and {features_b.shape[0]}"
        )
    if features_a.shape[0] == 0:
        raise ValueError("relational gram loss requires non-empty features")
    norm_a = F.normalize(features_a, dim=-1)
    norm_b = F.normalize(features_b, dim=-1)
    gram_a = norm_a @ norm_a.T
    gram_b = norm_b @ norm_b.T
    return (gram_a - gram_b).square().mean()


class EmaTanhBalancer:
    """EMA state plus tanh capping, shared by CAPMDistiller and NPRegularizer.

    apply() returns the raw loss unchanged until both EMAs exist (first step),
    then caps via ema_tanh_balanced_loss.  update() consumes per-step
    class-summed totals (CAPM's dm_total convention) and tracks the running
    per-class means.
    """

    def __init__(
        self,
        num_classes: int,
        enabled: bool = True,
        decay: float = 0.99,
        cap_multiplier: float = 3.0,
        eps: float = 1e-8,
    ):
        self.num_classes = int(num_classes)
        self.enabled = bool(enabled)
        self.decay = float(decay)
        self.cap_multiplier = float(cap_multiplier)
        self.eps = float(eps)
        self.dm_ema = 0.0
        self.np_ema = 0.0
        self.steps = 0

    def apply(self, raw_loss: torch.Tensor) -> torch.Tensor:
        if not self.enabled or self.steps == 0:
            return raw_loss
        return ema_tanh_balanced_loss(
            raw_loss,
            dm_ema=self.dm_ema,
            np_ema=self.np_ema,
            cap_multiplier=self.cap_multiplier,
            eps=self.eps,
        )

    def update(self, main_total: float, np_total: float) -> None:
        if not self.enabled:
            return
        dm_mean = float(main_total) / self.num_classes
        np_mean = float(np_total) / self.num_classes
        if self.steps == 0:
            self.dm_ema = dm_mean
            self.np_ema = np_mean
        else:
            self.dm_ema = self.decay * self.dm_ema + (1.0 - self.decay) * dm_mean
            self.np_ema = self.decay * self.np_ema + (1.0 - self.decay) * np_mean
        self.steps += 1
