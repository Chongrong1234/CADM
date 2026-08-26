"""Project layout checks for the no-augmentation CAPM baseline codebase."""

import os
import sys


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def test_method_registry_loads_the_active_implementations():
    import method  # noqa: F401  Trigger method registration.
    from registry import get_method, list_methods

    assert get_method("dm") is not None
    assert list_methods()["capm"] == "distiller"


def test_project_layout_files_exist():
    expected = [
        "config/methods/capm.yaml",
        "config/methods/capm_cifar10_ipc10.yaml",
        "config/methods/capm_debug_cifar10.yaml",
        "dataset/data.py",
        "loss/capm.py",
        "loss/optimal_transport.py",
        "method/capm.py",
        "method/common.py",
        "method/base.py",
        "method/dm.py",
        "method/m3d.py",
        "method/cafe.py",
        "method/idm.py",
        "method/iid.py",
        "method/dance.py",
        "method/ncfm.py",
        "method/random_baseline.py",
        "model/nets/convnet.py",
        "registry/methods.py",
        "utils/config.py",
        "utils/capm_targets.py",
        "utils/seed.py",
        "utils/evaluate.py",
        "scripts/run_capm.py",
        "scripts/run_method.py",
        "scripts/evaluate_synthetic.py",
        "scripts/train_checkpoint_pool.py",
        "scripts/train_dance_models.py",
        "scripts/train_ncfm_pool.py",
        "scripts/evaluate_real_upper.py",
        "scripts/plot_loss_curve.py",
        "scripts/smoke_capm_models.py",
        "scripts/materialize_selector_artifact.py",
    ]
    for rel in expected:
        assert os.path.exists(os.path.join(ROOT, rel)), rel

    removed = [
        "utils/diffaugment.py",
        "method/gradient_matching.py",
        "method/idc.py",
        "method/distribution_matching.py",
        "method/dsdm.py",
        "method/datadam.py",
        "method/optical.py",
        "method/wmdd.py",
        "method/coreset_baselines.py",
        "method/np_regularizer.py",
        "method/coreset",
    ]
    for rel in removed:
        assert not os.path.exists(os.path.join(ROOT, rel)), rel
