"""All condensation methods share this package and the project METHOD registry."""

import importlib
import pkgutil

from registry import get_method, list_methods, method_kind, register_method

from .base import BaseDistiller, BaseMethod, BaseSelector


def _autodiscover() -> None:
    for mod in pkgutil.iter_modules(__path__):
        if mod.name in {"base", "registry"}:
            continue
        importlib.import_module(f".{mod.name}", __package__)


_autodiscover()

__all__ = [
    "BaseDistiller",
    "BaseMethod",
    "BaseSelector",
    "get_method",
    "list_methods",
    "method_kind",
    "register_method",
]
