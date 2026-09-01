from .capm import (
    class_mean_loss,
    classification_ce_loss,
    classification_cos_margin_loss,
    ema_tanh_balanced_loss,
    greedy_prototype_loss,
    nearest_prototype_loss,
    relational_gram_loss,
    soft_weighted_prototype_loss,
)
from .optimal_transport import (multiscale_gaussian_relevance, optical_dm_loss,
                                sinkhorn_contribution)

__all__ = [
    "class_mean_loss",
    "classification_ce_loss",
    "classification_cos_margin_loss",
    "ema_tanh_balanced_loss",
    "greedy_prototype_loss",
    "nearest_prototype_loss",
    "relational_gram_loss",
    "soft_weighted_prototype_loss",
    "multiscale_gaussian_relevance",
    "optical_dm_loss",
    "sinkhorn_contribution",
]
