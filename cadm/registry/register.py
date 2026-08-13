from typing import Any, Callable, Dict, Optional, Type


class Register:
    def __init__(self, name: str):
        self._name = name
        self._register: Dict[str, Any] = {}

    @property
    def name(self) -> str:
        return self._name

    @property
    def registry(self) -> Dict[str, Any]:
        return self._register

    def has(self, key: str) -> bool:
        return key.strip().lower() in self._register

    def get(self, key: str):
        key = key.strip().lower()
        if key not in self._register:
            raise KeyError(
                f"Error: '{key}' is not registered in the '{self.name}' registry. "
                f"Available keys are: {list(self._register.keys())}"
            )
        return self._register[key]

    def register(self, name: Optional[str] = None) -> Callable:
        def decorator(cls: Any) -> Any:
            register_name = (name if name is not None else cls.__name__).strip().lower()
            if register_name in self._register:
                raise ValueError(f"Error: {register_name} is already registered!")
            self._register[register_name] = cls
            return cls

        return decorator


MODEL = Register("model")
DATASET = Register("dataset")
LOSS = Register("loss")
METHOD = Register("method")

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
        METHOD.register(key)(cls)
        _METHOD_KINDS[key] = kind
        cls.method_name = key
        cls.method_kind = kind
        return cls

    return decorator


def get_method(name: str) -> Type:
    return METHOD.get(canonical_name(name))


def method_kind(name: str) -> str:
    key = canonical_name(name)
    if key not in _METHOD_KINDS:
        raise KeyError(f"method {name!r} is not registered; available: {sorted(_METHOD_KINDS)}")
    return _METHOD_KINDS[key]


def list_methods() -> Dict[str, str]:
    return dict(sorted(_METHOD_KINDS.items()))
