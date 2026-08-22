"""Dataset package: light path helpers eagerly, torch-dependent loaders lazily."""

from .paths import normalize_name, resolve_data_path

__all__ = [
    "TinyImageNetValidation",
    "dataset_info",
    "extract_all_images",
    "load_dataset",
    "normalize_name",
    "resolve_data_path",
]

_LAZY = {"TinyImageNetValidation", "dataset_info", "extract_all_images", "load_dataset"}


def __getattr__(name: str):
    # PEP 562: keep `import dataset.paths` torch-free; heavy symbols load on demand.
    if name in _LAZY:
        from . import data

        value = getattr(data, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
