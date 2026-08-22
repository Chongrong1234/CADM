import os
import random

import numpy as np
import torch

_PERF_STRICT_ENV = "CAPM_PERF_STRICT"


def set_seeds(seed: int):
    """Seed every random source used by the single-process runners.

    同时开启低成本全局性能开关：matmul TF32（conv 的 TF32 本来就是 torch 默认）
    与 cudnn.benchmark（shape 固定的训练循环受益）。注意这会让 matmul 低阶位
    与纯 fp32 不同；需要逐位复现旧结果时设环境变量 CAPM_PERF_STRICT=1 关闭。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    strict = os.environ.get(_PERF_STRICT_ENV) == "1"
    torch.backends.cuda.matmul.allow_tf32 = not strict
    torch.backends.cudnn.benchmark = not strict
