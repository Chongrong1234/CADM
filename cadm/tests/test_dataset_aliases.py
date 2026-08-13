"""Dataset name/path alias handling."""

from dataset import load_dataset


def test_dataset_aliases_map_to_known_names():
    for name in ["CIFAR-10", "cifar10", "CIFAR-100", "svhn", "MNIST", "TinyImageNet"]:
        try:
            load_dataset(name, "/root/autodl-tmp", synthetic=True)
        except Exception as e:
            raise AssertionError(f"{name} should load in synthetic mode: {e}")


def test_data_path_resolution_prefers_existing_subdir(tmp_path):
    from dataset.paths import resolve_data_path

    (tmp_path / "cifar-10").mkdir()
    (tmp_path / "cifar-100").mkdir()
    assert resolve_data_path("CIFAR10", str(tmp_path)) == str(tmp_path / "cifar-10")
    assert resolve_data_path("CIFAR100", str(tmp_path)) == str(tmp_path / "cifar-100")
