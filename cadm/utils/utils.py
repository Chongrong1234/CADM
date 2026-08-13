import random

import numpy as np
import torch
import yaml


def read_cfg(path: str):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
