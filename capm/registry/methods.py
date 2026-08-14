from typing import Callable, Dict, Type

_METHODS: Dict[str, Type] = {}
_METHOD_KINDS: Dict[str, str] = {}
_METHOD_ALIASES = {
    "k-center": "kcenter",
    "k_center": "kcenter",
    "cafe+dsa": "cafe_dsa",
    "cafe-dsa": "cafe_dsa",
}


def canonical_name(name: str) -> str:
    """Normalize user-facing method names to the shared METHOD registry key."""
    key = name.strip().lower()
    return _METHOD_ALIASES.get(key, key)


def register_method(name: str, kind: str) -> Callable[[Type], Type]:
    """Register a selector or distiller in the project's single method registry."""
    if kind not in ("distiller", "selector"):
        raise ValueError(f"invalid method kind {kind!r}")
    key = canonical_name(name)

    def decorator(cls: Type) -> Type:
        if key in _METHODS:
            raise ValueError(f"method {key!r} is already registered")
        _METHODS[key] = cls
        _METHOD_KINDS[key] = kind
        cls.method_name = key
        cls.method_kind = kind
        return cls

    return decorator


def get_method(name: str) -> Type:
    key = canonical_name(name)
    if key not in _METHODS:
        raise KeyError(f"method {name!r} is not registered; available: {sorted(_METHODS)}")
    return _METHODS[key]


def method_kind(name: str) -> str:
    key = canonical_name(name)
    if key not in _METHOD_KINDS:
        raise KeyError(f"method {name!r} is not registered; available: {sorted(_METHOD_KINDS)}")
    return _METHOD_KINDS[key]


def list_methods() -> Dict[str, str]:
    return dict(sorted(_METHOD_KINDS.items()))
