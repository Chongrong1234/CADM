"""DM 家族方法包：pkgutil 自动 import 子模块（触发 @register_method 自注册）。

家族共享基建在 common.py；新增家族方法 = 新建一个 .py + 装饰器注册。
"""

import importlib
import pkgutil


def _autodiscover() -> None:
    for mod in pkgutil.iter_modules(__path__):
        if mod.name == "common":
            continue
        importlib.import_module(f".{mod.name}", __package__)


_autodiscover()
