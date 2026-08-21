"""Losses for Cross-Architecture Prototype Matching."""

import torch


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
    if features.shape[0] != prototypes.shape[0]:
        raise ValueError(
            "greedy prototype matching requires the same number of synthetic "
            f"features and prototypes, got {features.shape[0]} and {prototypes.shape[0]}"
        )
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
    if len(row_indices) != num_items:
        raise RuntimeError("greedy prototype matching failed to assign all pairs")

    rows = torch.as_tensor(row_indices, dtype=torch.long, device=features.device)
    cols = torch.as_tensor(col_indices, dtype=torch.long, device=features.device)
    return distances[rows, cols].mean()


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
