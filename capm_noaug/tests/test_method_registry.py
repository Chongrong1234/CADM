"""Method/config registry coverage for the no-augmentation engineering scaffold."""

from pathlib import Path

import method  # noqa: F401  Register all methods.
from registry import get_method, list_methods, method_kind
from utils.config import load_method_config

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config" / "methods"

EXPECTED = {
    "random": "selector",
    "cafe": "distiller",
    "capm": "distiller",
    "dm": "distiller",
    "idm": "distiller",
    "m3d": "distiller",
    "dance": "distiller",
    "ncfm": "distiller",
    "iid": "distiller",
}


def test_exactly_the_nine_methods_are_registered():
    methods = list_methods()
    assert set(methods) == set(EXPECTED)
    for name, kind in EXPECTED.items():
        assert methods[name] == kind
        assert method_kind(name) == kind
        assert get_method(name) is not None


def test_method_configs_exist_and_load():
    for name in EXPECTED:
        cfg = load_method_config(name)
        assert cfg["dataset"] == "CIFAR10"
        assert "paths" in cfg


def test_every_yaml_in_config_methods_strict_loads():
    yamls = sorted(CONFIG_DIR.glob("*.yaml"))
    assert yamls, "config/methods 下应至少有一个 YAML"
    for path in yamls:
        if path.stem in EXPECTED:
            load_method_config(path.stem)
        else:
            # capm_* 配方：作为 capm 默认全集上的严格补丁加载。
            load_method_config("capm", user_config=str(path))
