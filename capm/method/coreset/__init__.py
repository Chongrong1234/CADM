"""Coreset 选择方法子包：移植自 DeepCore（methods 子包），本地维护。

仅导出 CoresetMethod / EarlyTrain / Uniform / Herding / kCenterGreedy，
不含 DeepCore 中 scipy 等额外依赖的方法。
"""

from .coresetmethod import CoresetMethod
from .earlytrain import EarlyTrain
from .herding import Herding
from .kcentergreedy import kCenterGreedy
from .uniform import Uniform

__all__ = ["CoresetMethod", "EarlyTrain", "Uniform", "Herding", "kCenterGreedy"]
