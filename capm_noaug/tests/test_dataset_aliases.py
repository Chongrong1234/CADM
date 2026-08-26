"""Dataset path resolution tests."""

import pytest


def test_data_path_resolution_uses_fixed_layout(tmp_path):
    from dataset.paths import resolve_data_path

    assert resolve_data_path("CIFAR10", str(tmp_path)) == str(tmp_path / "cifar-10")
    assert resolve_data_path("CIFAR100", str(tmp_path)) == str(tmp_path / "cifar-100")
    assert resolve_data_path("TinyImageNet", str(tmp_path)) == str(
        tmp_path / "tiny-imagenet-200"
    )
    assert resolve_data_path("SVHN", str(tmp_path)) == str(tmp_path)
    assert resolve_data_path("MNIST", str(tmp_path)) == str(tmp_path)


def test_dataset_names_must_be_standard():
    from dataset.paths import normalize_name

    assert normalize_name("CIFAR10") == "CIFAR10"
    with pytest.raises(ValueError, match="标准名"):
        normalize_name("cifar-10")


def test_data_root_env_override(monkeypatch, tmp_path):
    from dataset import paths

    monkeypatch.setenv(paths.ENV_DATA_ROOT, str(tmp_path))
    assert paths.default_data_root() == tmp_path
    assert paths.resolve_data_path("CIFAR10") == str(tmp_path / "cifar-10")


def test_resolve_data_path_falls_back_to_builtin_default(monkeypatch):
    from dataset import paths

    monkeypatch.delenv(paths.ENV_DATA_ROOT, raising=False)
    assert paths.default_data_root() == paths.DEFAULT_DATA_ROOT
    assert paths.resolve_data_path("SVHN") == str(paths.DEFAULT_DATA_ROOT)
