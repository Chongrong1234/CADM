"""Method/config registry coverage for the expanded engineering scaffold."""

import method  # noqa: F401  Register all methods.
from registry import get_method, list_methods, method_kind
from utils.config import load_method_config


EXPECTED = {
    "random": "selector",
    "herding": "selector",
    "kcenter": "selector",
    "dc": "distiller",
    "dsa": "distiller",
    "idc": "distiller",
    "dream": "distiller",
    "dcc": "distiller",
    "dsac": "distiller",
    "mtt": "distiller",
    "att": "distiller",
    "ftd": "distiller",
    "tesla": "distiller",
    "cafe": "distiller",
    "cafe_dsa": "distiller",
    "datadam": "distiller",
    "dm": "distiller",
    "idm": "distiller",
    "m3d": "distiller",
    "dance": "distiller",
    "dsdm": "distiller",
    "ncfm": "distiller",
    "iid": "distiller",
    "wmdd": "distiller",
    "optical": "distiller",
    "cadm": "distiller",
}


def test_all_requested_methods_are_registered():
    methods = list_methods()
    for name, kind in EXPECTED.items():
        assert methods[name] == kind
        assert method_kind(name) == kind
        assert get_method(name) is not None


def test_method_configs_exist_and_load():
    for name in EXPECTED:
        cfg = load_method_config(name)
        assert cfg["dataset"] == "CIFAR10"
        assert "paths" in cfg


def test_paper_name_aliases():
    assert method_kind("CAFE+DSA") == "distiller"
    cfg = load_method_config("CAFE+DSA")
    assert cfg["dsa"] is True
