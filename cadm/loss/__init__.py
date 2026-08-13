from .cadm import class_means, center, cosine_gram, l_cadm, l_match
from .cf import CFCosLoss, CFLoss, cf_discrepancy
from .matching import (MeanMatchLoss, class_gram_mismatch, covariance_mismatch,
                       energy_distance, gram_mismatch, mean_matching_loss,
                       polynomial_mmd, rbf_mmd, sliced_wasserstein)

__all__ = [
    "CFCosLoss",
    "CFLoss",
    "MeanMatchLoss",
    "cf_discrepancy",
    "class_gram_mismatch",
    "class_means",
    "center",
    "cosine_gram",
    "covariance_mismatch",
    "energy_distance",
    "gram_mismatch",
    "l_cadm",
    "l_match",
    "mean_matching_loss",
    "polynomial_mmd",
    "rbf_mmd",
    "sliced_wasserstein",
]
