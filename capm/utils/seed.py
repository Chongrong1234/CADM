import random

import numpy as np
import torch


def set_seeds(seed: int):
    """Seed every random source used by the single-process runners."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
