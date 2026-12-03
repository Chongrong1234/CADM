"""Verify the standalone second-meeting experiment bundle before GPU use."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import method  # noqa: F401  Register every bundled method.
from dataset.paths import resolve_data_path
from registry import get_method, method_kind
from utils.config import load_method_config, load_np_config
from utils.profiling import nvtx_range


PATCH_METHODS = {
    "dm_global_mean.yaml": "dm_global_mean",
    "dm_momentum0.yaml": "dm",
    "dm_momentum09.yaml": "dm",
    "dm_rded_cifar10_ipc10.yaml": "dm_rded",
    "qwen_dm_only_momentum0.yaml": "dm_qwen_vl_oracle_centroid",
    "qwen_herding_ipc10.yaml": "dm_qwen_vl_oracle_centroid",
    "qwen_momentum0.yaml": "dm_qwen_vl_oracle_centroid",
    "qwen_momentum09.yaml": "dm_qwen_vl_oracle_centroid",
    "qwen_rded_mosaic_ipc40.yaml": "dm_qwen_vl_oracle_centroid",
    "qwen3vl_embedding_2b.yaml": "dm_qwen_vl_oracle_centroid",
    "rded_official_cifar10_ipc10.yaml": "rded",
}
EXPECTED_GROUPS = {
    "dm_variants",
    "train_kmeans",
    "rded",
    "qwen_herding",
    "qwen_mosaic",
    "qwen_2b",
    "qwen_momentum",
    "all",
}


@dataclass
class Check:
    name: str
    passed: bool
    detail: str


def _record(checks: list[Check], name: str, condition: bool, detail: str) -> None:
    checks.append(Check(name=name, passed=bool(condition), detail=detail))


def _import_version(name: str) -> str:
    module = importlib.import_module(name)
    return str(getattr(module, "__version__", "installed"))


def verify_code() -> tuple[list[Check], dict[str, dict[str, Any]]]:
    checks: list[Check] = []
    configs: dict[str, dict[str, Any]] = {}
    _record(checks, "bundle_root", (ROOT / "README.md").is_file(), str(ROOT))
    for module_name in ("torch", "torchvision", "numpy", "yaml"):
        try:
            version = _import_version(module_name)
        except Exception as exc:  # report every missing/broken dependency together
            _record(checks, f"import:{module_name}", False, repr(exc))
        else:
            _record(checks, f"import:{module_name}", True, version)

    for method_name in ("dm", "dm_global_mean", "rded", "dm_rded", "dm_qwen_vl_oracle_centroid"):
        try:
            cls = get_method(method_name)
            kind = method_kind(method_name)
        except Exception as exc:
            _record(checks, f"registry:{method_name}", False, repr(exc))
        else:
            _record(checks, f"registry:{method_name}", kind == "distiller", cls.__name__)

    patch_root = ROOT / "config" / "experiments" / "qwen_second_meeting"
    actual_patches = {path.name for path in patch_root.glob("*.yaml")}
    _record(
        checks,
        "experiment_patch_set",
        actual_patches == set(PATCH_METHODS),
        f"found={sorted(actual_patches)}",
    )
    for patch_name, method_name in PATCH_METHODS.items():
        try:
            cfg = load_method_config(method_name, str(patch_root / patch_name))
        except Exception as exc:
            _record(checks, f"config:{patch_name}", False, repr(exc))
        else:
            configs[patch_name] = cfg
            _record(
                checks,
                f"config:{patch_name}",
                cfg["dataset"] == "CIFAR10" and int(cfg["seed"]) == 42,
                f"method={method_name}, ipc={cfg['ipc']}",
            )

    try:
        dm_cfg = load_method_config("dm")
        for value in (5.0, 1.0, 0.2):
            np_cfg = load_np_config(
                str(ROOT / "config" / "np_kmeans_greedy.yaml"),
                dm_cfg,
                [f"lambda_np={value}"],
            )
            if float(np_cfg["lambda_np"]) != value:
                raise RuntimeError(f"NP lambda override failed for {value}")
    except Exception as exc:
        _record(checks, "np_lambda_grid", False, repr(exc))
    else:
        _record(checks, "np_lambda_grid", True, "5.0, 1.0, 0.2")

    queue_path = ROOT / "scripts" / "run_second_meeting_matrix.sh"
    queue = queue_path.read_text(encoding="utf-8") if queue_path.is_file() else ""
    queue_contract = (
        'SEEDS=(42 43 44)' in queue
        and 'LAMBDAS=(5.0 1.0 0.2)' in queue
        and '[[ -n "${TMUX:-}" ]]' in queue
        and "run_qwen_experiment_preflight.sh" in queue
        and "validate_run_resume.py" in queue
        and all(f"{group})" in queue or f"{group}|" in queue for group in EXPECTED_GROUPS)
    )
    _record(checks, "formal_queue_contract", queue_contract, str(queue_path))
    return checks, configs


def verify_assets(configs: dict[str, dict[str, Any]], device: str) -> list[Check]:
    checks: list[Check] = []
    requested = torch.device(device)
    cuda_ok = requested.type != "cuda" or torch.cuda.is_available()
    detail = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CUDA unavailable"
    _record(checks, "device", cuda_ok, detail)
    for command in ("bash", "tmux"):
        _record(checks, f"executable:{command}", shutil.which(command) is not None, str(shutil.which(command)))
    for module_name in ("transformers", "qwen_vl_utils", "accelerate"):
        try:
            version = _import_version(module_name)
        except Exception as exc:
            _record(checks, f"qwen_import:{module_name}", False, repr(exc))
        else:
            _record(checks, f"qwen_import:{module_name}", True, version)

    qwen8 = configs.get("qwen_herding_ipc10.yaml") or load_method_config(
        "dm_qwen_vl_oracle_centroid"
    )
    qwen2 = configs.get("qwen3vl_embedding_2b.yaml")
    for label, cfg in (("qwen8b", qwen8), ("qwen2b", qwen2)):
        if cfg is None:
            _record(checks, f"asset:{label}", False, "configuration did not load")
            continue
        model_path = Path(str(cfg["qwen_oracle"]["model_path"]))
        script = model_path / "scripts" / "qwen3_vl_embedding.py"
        _record(checks, f"asset:{label}", model_path.is_dir() and script.is_file(), str(model_path))

    data_path = resolve_data_path("CIFAR10", qwen8.get("data_path"))
    _record(checks, "asset:cifar10", Path(data_path).exists(), str(data_path))

    rded_cfg = load_method_config("rded")
    observer = ROOT / str(rded_cfg["rded"]["observer"]["checkpoint"])
    _record(checks, "asset:rded_observer", observer.is_file(), str(observer))

    np_cfg = load_np_config(str(ROOT / "config" / "np_kmeans_greedy.yaml"), load_method_config("dm"))
    pool_root = ROOT / str(np_cfg["pool"]["ckpt_dir"]) / "CIFAR10"
    missing = [
        str(pool_root / f"{arch}_epoch{epoch}.pt")
        for arch in np_cfg["pool"]["archs"]
        for epoch in np_cfg["pool"]["checkpoint_epochs"]
        if not (pool_root / f"{arch}_epoch{epoch}.pt").is_file()
    ]
    _record(
        checks,
        "asset:teacher_pool",
        not missing,
        "60 checkpoints present" if not missing else f"missing {len(missing)}; first={missing[0]}",
    )
    return checks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", action="store_true", help="also require real GPU/data/model assets")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--json", dest="json_path", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with nvtx_range("verify_second_meeting_bundle"):
        checks, configs = verify_code()
        if args.assets:
            checks.extend(verify_assets(configs, args.device))
    payload = {
        "bundle_root": str(ROOT),
        "assets_checked": bool(args.assets),
        "passed": all(check.passed for check in checks),
        "checks": [asdict(check) for check in checks],
    }
    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    print(rendered)
    if args.json_path:
        output = Path(args.json_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")
    if not payload["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
