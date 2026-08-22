"""Project layout checks for the maintained CAPM codebase."""

import os
import sys


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def test_method_registry_loads_the_active_implementations():
    import method  # noqa: F401  Trigger method registration.
    from registry import get_method, list_methods

    assert get_method("dm") is not None
    # Phase 3 起 CAPM 并入统一 registry（单进程入口；DDP 仍走 scripts/run_capm.py）。
    assert list_methods()["capm"] == "distiller"


def test_project_layout_files_exist():
    expected = [
        "config/methods/capm_cifar10_ipc10.yaml",
        "config/methods/capm_debug_cifar10.yaml",
        "dataset/data.py",
        "loss/capm.py",
        "loss/optimal_transport.py",
        "method/optical.py",
        "method/capm.py",
        "method/common.py",
        "method/wmdd.py",
        "model/nets/convnet.py",
        "registry/methods.py",
        "utils/config.py",
        "utils/capm_targets.py",
        "utils/seed.py",
        "scripts/run_capm.py",
        "scripts/plot_loss_curve.py",
        "scripts/smoke_capm_models.py",
        "scripts/train_checkpoint_pool.py",
        "scripts/evaluate_synthetic.py",
        "scripts/run_method.py",
    ]
    for rel in expected:
        assert os.path.exists(os.path.join(ROOT, rel)), rel

    assert not os.path.exists(os.path.join(ROOT, "configs"))
    assert not os.path.exists(os.path.join(ROOT, "config/recipes"))
    # Phase 3 起 capm 走严格合并默认配置（config/methods/capm.yaml）。
    assert os.path.exists(os.path.join(ROOT, "config/methods/capm.yaml"))
    assert not os.path.exists(os.path.join(ROOT, "script"))
    assert not os.path.exists(os.path.join(ROOT, "method/dm_family"))
    assert not os.path.exists(os.path.join(ROOT, "method/prototype.py"))
    assert not os.path.exists(os.path.join(ROOT, "loss/prototype.py"))
    assert not os.path.exists(os.path.join(ROOT, "pipeline.py"))
    assert not os.path.exists(os.path.join(ROOT, "factory"))
