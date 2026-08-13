"""Smoke tests for the single-layer ImageBindDC-style project layout."""

import os
import sys


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def test_facade_registries_create_objects():
    import dataset  # noqa: F401
    import loss  # noqa: F401
    import method  # noqa: F401
    import model  # noqa: F401
    from factory import create_dataset, create_loss, create_model
    from registry import METHOD

    ds = create_dataset("CIFAR10", dataset_name="CIFAR10", synthetic=True)
    assert ds.num_class == 10
    assert ds.build("train") is not None

    model_builder = create_model("MLP", channel=3, num_classes=10, im_size=(32, 32))
    assert model_builder.build() is not None

    assert create_loss("mean_match_loss") is not None
    assert METHOD.get("dm") is not None


def test_facade_layout_files_exist():
    expected = [
        "base/base_dataset.py",
        "config/experiments/default.yaml",
        "config/methods/cadm.yaml",
        "config/recipes/cadm_cifar10_ipc10.yaml",
        "dataset/cadm_dataset.py",
        "dataset/data.py",
        "factory/factory.py",
        "loss/cadm.py",
        "loss/cf.py",
        "method/cadm.py",
        "method/dm_family/generic.py",
        "model/builder.py",
        "model/nets/convnet.py",
        "registry/register.py",
        "utils/config.py",
        "utils/precompute.py",
        "utils/trainer.py",
        "pipeline.py",
        "scripts/run_method.py",
        "scripts/smoke/dm.sh",
    ]
    for rel in expected:
        assert os.path.exists(os.path.join(ROOT, rel)), rel

    assert not os.path.exists(os.path.join(ROOT, "cadm"))
    assert not os.path.exists(os.path.join(ROOT, "configs"))
    assert not os.path.exists(os.path.join(ROOT, "script"))
