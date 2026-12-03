"""Pure contract tests for the Qwen Oracle method.

These tests intentionally do not load the 8B checkpoint.  The remote model
and its pinned environment are exercised by the separate smoke gate.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import pytest
from types import SimpleNamespace

from method.dm_qwen_vl_oracle_centroid import _centroid, _weighted_gradient_ratio
from method.qwen_experiment_utils import (
    compose_same_class_mosaics,
    cycle_ranked_indices,
    ranked_nearest_indices,
)
from method.base import BaseDistiller
from model.qwen_vl_embedder import QwenVLEmbedder
from registry import get_method
from utils.config import load_method_config
from utils.qwen_oracle_gates import qwen_oracle_gate_payload, qwen_oracle_gate_signature


def test_qwen_oracle_is_registered_and_config_is_locked():
    assert get_method("dm_qwen_vl_oracle_centroid").__name__ == "DMQwenVLOracleCentroid"
    cfg = load_method_config("dm_qwen_vl_oracle_centroid")
    assert cfg["seed"] == 42
    assert cfg["ipc"] == 10
    assert cfg["dsa"] is True
    assert cfg["diffaug_impl"] == "official"
    assert cfg["loss_reduction"] == "sum"
    assert cfg["qwen_oracle"]["lambda"] == 1.0
    assert cfg["qwen_oracle"]["loss_reduction"] == "mean"
    assert cfg["qwen_oracle"]["output_dim"] == 4096
    assert cfg["qwen_oracle"]["centroid_algorithm_version"] == (
        "l2norm_image_mean_l2norm_v2_layout_aware"
    )
    assert cfg["qwen_oracle"]["input_layout"] == "single"
    assert cfg["qwen_oracle"]["mosaic_factor"] == 1
    assert cfg["qwen_oracle"]["max_length"] == 8192
    assert cfg["qwen_oracle"]["require_precomputed_cache"] is True
    assert cfg["qwen_oracle"]["test_centroid_cache"].endswith("_v4.pt")
    assert cfg["initialization"]["cycle_size"] == 10
    assert cfg["distill"]["iterations"] == 20000
    assert cfg["eval"]["augment_train"] is True
    assert cfg["eval"]["scheduler"] == "dm_official"


def test_noaug_qwen_oracle_is_registered_and_locks_both_training_phases():
    cls = get_method("dm_qwen_vl_oracle_centroid_noaug")
    assert cls.__name__ == "DMQwenVLOracleCentroidNoAug"
    cfg = load_method_config("dm_qwen_vl_oracle_centroid_noaug")
    assert cfg["dsa"] is False
    assert cfg["loss_reduction"] == "sum"
    assert cfg["distill"]["batch_real_per_class"] == 256
    assert cfg["eval"]["augment_train"] is False
    assert cfg["eval"]["scheduler"] == "dm_official"
    assert cfg["qwen_oracle"]["loss_reduction"] == "mean"
    assert cfg["qwen_oracle"]["syn_batch_size"] == cfg["ipc"]

    instance = object.__new__(cls)
    instance.loss_reduction = "sum"
    instance.use_dsa = False
    instance.cfg = cfg
    instance._validate_dm_recipe()
    instance.use_dsa = True
    with pytest.raises(ValueError, match="dsa=false"):
        instance._validate_dm_recipe()


def test_qwen_gate_signature_covers_preprocessing_and_loss_configuration():
    cfg = load_method_config("dm_qwen_vl_oracle_centroid")
    baseline = qwen_oracle_gate_signature(cfg)
    payload = qwen_oracle_gate_payload(cfg)
    assert payload["qwen_oracle"]["image_min_pixels"] == 4096
    assert payload["qwen_oracle"]["image_max_pixels"] == 1843200
    cfg["qwen_oracle"]["max_length"] = 1024
    assert qwen_oracle_gate_signature(cfg) != baseline
    cfg = load_method_config("dm_qwen_vl_oracle_centroid")
    baseline = qwen_oracle_gate_signature(cfg)
    cfg["qwen_oracle"]["test_centroid_cache"] = "/a/session-specific/cache.pt"
    assert qwen_oracle_gate_signature(cfg) == baseline
    noaug = load_method_config("dm_qwen_vl_oracle_centroid_noaug")
    assert qwen_oracle_gate_payload(noaug)["dm_recipe"]["dsa"] is False
    assert qwen_oracle_gate_payload(noaug)["eval_recipe"]["augment_train"] is False
    assert qwen_oracle_gate_signature(noaug) != baseline


def test_qwen_control_keeps_the_dm_recipe_identical_to_plain_dm():
    dm = load_method_config("dm")
    qwen = load_method_config("dm_qwen_vl_oracle_centroid")
    for key in (
        "model",
        "init",
        "image_momentum",
        "dsa",
        "dsa_strategy",
        "dsa_pad",
        "diffaug_impl",
        "loss_reduction",
    ):
        assert qwen[key] == dm[key]
    for key in ("iterations", "image_lr", "batch_real_per_class"):
        assert qwen["distill"][key] == dm["distill"][key]
    for key in ("epochs", "lr", "momentum", "weight_decay", "scheduler", "augment_train"):
        assert qwen["eval"][key] == dm["eval"][key]


def test_run_tag_is_part_of_the_artifact_directory_contract(tmp_path):
    class StubDistiller(BaseDistiller):
        method_name = "stub_qwen"
        method_kind = "distiller"

        def distill(self):
            return {
                "images": torch.zeros(1, 3, 2, 2),
                "labels": torch.zeros(1, dtype=torch.long),
            }

        def _validate(self, result):
            return result

    def run(tag):
        cfg = {
            "dataset": "CIFAR10",
            "ipc": 1,
            "seed": 42,
            "run_tag": tag,
            "paths": {"results_dir": str(tmp_path)},
        }
        return StubDistiller(cfg, None, None, "cpu").run()

    l500 = run("qwen_oracle_l500")
    l100 = run("qwen_oracle_l100")
    assert l500 != l100
    assert l500.name == "qwen_oracle_l500_CIFAR10_ipc1_seed42"
    assert l100.name == "qwen_oracle_l100_CIFAR10_ipc1_seed42"


def test_formal_queue_defaults_to_schema4_cache_and_validates_it_before_runs():
    script = (
        Path(__file__).resolve().parents[1] / "scripts" / "run_qwen_oracle_3seed.sh"
    ).read_text(encoding="utf-8")
    assert "test_centroids_v4.pt" in script
    assert "test_centroids_v3.pt" not in script
    assert '--cache "${CACHE}"' in script


def test_noaug_formal_queue_uses_dedicated_method_and_gate():
    script = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_qwen_oracle_noaug_3seed.sh"
    ).read_text(encoding="utf-8")
    assert 'METHOD="dm_qwen_vl_oracle_centroid_noaug"' in script
    assert '--method "${METHOD}"' in script
    assert 'qwen_oracle_noaug_${TAG}' in script
    assert "lambda5" in script and "lambda1" in script and "lambda02" in script


def test_qwen_centroid_normalizes_class_mean():
    embeddings = torch.tensor([[3.0, 0.0], [0.0, 4.0]])
    center = _centroid(embeddings)
    expected = torch.tensor([3.0, 4.0]) / 5.0
    torch.testing.assert_close(center, expected)


def test_qwen_mean_reduction_is_over_dimensions():
    synthetic = torch.tensor([1.0, 3.0])
    target = torch.tensor([0.0, 1.0])
    loss = (synthetic - target).square().mean()
    assert loss.item() == 2.5


def test_qwen_gradient_ratio_is_weighted_and_explicit():
    assert _weighted_gradient_ratio(4.0, 0.2, 5.0) == 0.25
    assert _weighted_gradient_ratio(0.0, 0.2, 5.0) is None


def test_qwen_class_losses_are_summed_not_averaged():
    instance = object.__new__(get_method("dm_qwen_vl_oracle_centroid"))
    instance.num_classes = 2
    instance.ipc = 2
    instance.input_layout = "single"
    instance.test_centroids = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    instance.embedder = lambda values: torch.nn.functional.normalize(values, dim=-1)
    images = torch.tensor(
        [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]],
        requires_grad=True,
    )

    value, gradient, errors = instance._qwen_component(images)

    expected = sum(errors)
    torch.testing.assert_close(value, expected)
    assert value.item() == 1.0
    assert gradient.shape == images.shape
    assert torch.isfinite(gradient).all()


def test_lambda_zero_skips_qwen_and_returns_exact_zero_gradient():
    instance = object.__new__(get_method("dm_qwen_vl_oracle_centroid"))
    instance.oracle_lambda = 0.0
    instance.num_classes = 2
    images = torch.randn(4, 3, 2, 2)
    value, gradient, errors = instance._qwen_component_or_zero(images)
    assert value.item() == 0.0
    assert len(errors) == 2 and all(error.item() == 0.0 for error in errors)
    torch.testing.assert_close(gradient, torch.zeros_like(images))


def test_short_run_gate_validates_runtime_normalization_and_diagnostics(tmp_path):
    cfg = load_method_config("dm_qwen_vl_oracle_centroid")
    signature = qwen_oracle_gate_signature(cfg)
    artifact = tmp_path / "artifact.pt"
    history = tmp_path / "history.json"
    diagnostics = tmp_path / "diagnostics.json"
    meta = tmp_path / "meta.json"
    report = tmp_path / "short_run_gate.json"
    torch.save({"images": torch.zeros(100, 3, 32, 32)}, artifact)
    history.write_text(
        json.dumps(
            [
                {"iter": index, "loss": 1.0, "l_dm": 0.9, "l_qwen_oracle": 0.1}
                for index in range(1, 11)
            ]
        ),
        encoding="utf-8",
    )
    diagnostics.write_text(
        json.dumps(
            {
                "preflight_config_signature": signature,
                "records": [
                    {
                        "dm_grad_norm": 1.0,
                        "qwen_grad_norm": 0.1,
                        "weighted_qwen_grad_norm": 0.1,
                        "weighted_qwen_to_dm_grad_ratio": 0.1,
                        "grad_cosine": 0.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    meta.write_text(
        json.dumps(
            {
                "config": {
                    "dataset_info": {
                        "mean": [0.4914, 0.4822, 0.4465],
                        "std": [0.2023, 0.1994, 0.2010],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    capm_root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [
            sys.executable,
            "scripts/validate_qwen_oracle_short_run.py",
            "--artifact", str(artifact),
            "--history", str(history),
            "--diagnostics", str(diagnostics),
            "--meta", str(meta),
            "--report-json", str(report),
            "--min-iterations", "10",
        ],
        cwd=capm_root,
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(report.read_text(encoding="utf-8"))["gate_passed"] is True


def test_formal_gate_rejects_unbound_evidence_and_accepts_bound_reports(tmp_path):
    cfg = load_method_config("dm_qwen_vl_oracle_centroid")
    signature = qwen_oracle_gate_signature(cfg)
    parity = tmp_path / "parity.json"
    diagnostics = tmp_path / "diagnostics.json"
    short_run = tmp_path / "short.json"
    cache = tmp_path / "centroids_v3.pt"
    centroids = torch.nn.functional.normalize(torch.ones(10, 4096), p=2, dim=1)
    torch.save(
        {
            "centroids": centroids,
            "model_id": cfg["qwen_oracle"]["model_id"],
            "revision": cfg["qwen_oracle"]["revision"],
            "output_dim": 4096,
            "centroid_algorithm_version": cfg["qwen_oracle"]["centroid_algorithm_version"],
            "normalization": cfg["normalization"],
            "cache_schema_version": 4,
            "dataset": cfg["dataset"],
            "split": "test",
            "instruction": cfg["qwen_oracle"]["instruction"],
            "input_layout": "single",
            "mosaic_factor": 1,
            "source_class_counts": [1000] * 10,
            "class_counts": [1000] * 10,
            "dataset_fingerprint": "0" * 64,
            "embedder_provenance": {"adapter_sha256": "0" * 64},
        },
        cache,
    )
    parity.write_text(
        json.dumps(
            {
                "gate_passed": True,
                "preflight_config_signature": signature,
                "pixel_max_abs": 0.01,
                "embedding_cosine_min": 0.9999,
                "input_gradient_norm": 1.0,
                "input_gradient_finite": True,
                "metadata_exact": {
                    "input_ids": True,
                    "attention_mask": True,
                    "image_grid_thw": True,
                },
                "thresholds": {"max_pixel_abs": 0.25, "min_embedding_cosine": 0.999},
            }
        ),
        encoding="utf-8",
    )
    diagnostics.write_text(
        json.dumps(
            {
                "preflight_config_signature": signature,
                "oracle_lambda": 1.0,
                "weighted_qwen_to_dm_formula": "abs(lambda)*norm(g_qwen)/norm(g_dm)",
                "records": [
                    {
                        "dm_grad_norm": 1.0,
                        "qwen_grad_norm": 0.1,
                        "weighted_qwen_to_dm_grad_ratio": 0.1,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    short_run.write_text(
        json.dumps(
            {
                "gate_passed": True,
                "preflight_config_signature": signature,
                "iterations": 10,
            }
        ),
        encoding="utf-8",
    )
    capm_root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [
            sys.executable,
            "scripts/validate_qwen_oracle_gates.py",
            "--cache", str(cache),
            "--parity-json", str(parity),
            "--preflight-diagnostics", str(diagnostics),
            "--short-run-json", str(short_run),
        ],
        cwd=capm_root,
        check=True,
        capture_output=True,
        text=True,
    )
    short_run.write_text(
        json.dumps({"gate_passed": True, "preflight_config_signature": "stale", "iterations": 10}),
        encoding="utf-8",
    )
    rejected = subprocess.run(
        [
            sys.executable,
            "scripts/validate_qwen_oracle_gates.py",
            "--cache", str(cache),
            "--parity-json", str(parity),
            "--preflight-diagnostics", str(diagnostics),
            "--short-run-json", str(short_run),
        ],
        cwd=capm_root,
        capture_output=True,
        text=True,
    )
    assert rejected.returncode != 0
    assert "different Qwen configuration" in rejected.stderr

    stale_payload = torch.load(cache, map_location="cpu", weights_only=False)
    stale_payload["cache_schema_version"] = 3
    torch.save(stale_payload, cache)
    stale_cache = subprocess.run(
        [
            sys.executable,
            "scripts/validate_qwen_oracle_gates.py",
            "--cache", str(cache),
            "--parity-json", str(parity),
            "--preflight-diagnostics", str(diagnostics),
            "--short-run-json", str(short_run),
        ],
        cwd=capm_root,
        capture_output=True,
        text=True,
    )
    assert stale_cache.returncode != 0
    assert "schema must be 4" in stale_cache.stderr


def test_same_class_mosaic_is_exact_row_major_and_differentiable():
    patches = torch.arange(4.0).view(4, 1, 1, 1).requires_grad_(True)
    mosaic = compose_same_class_mosaics(patches, factor=2)
    assert tuple(mosaic.shape) == (1, 1, 2, 2)
    torch.testing.assert_close(
        mosaic,
        torch.tensor([[[[0.0, 1.0], [2.0, 3.0]]]]),
    )
    mosaic.square().sum().backward()
    torch.testing.assert_close(patches.grad.flatten(), torch.tensor([0.0, 2.0, 4.0, 6.0]))


def test_same_class_mosaic_matches_rded_position_major_grouping():
    patches = torch.arange(8.0).view(8, 1, 1, 1)
    mosaics = compose_same_class_mosaics(patches, factor=2)
    torch.testing.assert_close(
        mosaics,
        torch.tensor(
            [
                [[[0.0, 2.0], [4.0, 6.0]]],
                [[[1.0, 3.0], [5.0, 7.0]]],
            ]
        ),
    )


def test_same_class_mosaic_rejects_partial_groups():
    with pytest.raises(ValueError, match="multiple"):
        compose_same_class_mosaics(torch.zeros(3, 3, 32, 32), factor=2)


def test_qwen_herding_ranks_nearest_and_repeats_one_round():
    embeddings = torch.tensor(
        [[1.0, 0.0], [0.8, 0.2], [0.0, 1.0], [0.2, 0.8]]
    )
    embeddings = torch.nn.functional.normalize(embeddings, dim=1)
    labels = torch.tensor([0, 0, 1, 1])
    centers = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    ranked = ranked_nearest_indices(
        embeddings, labels, centers, num_classes=2
    )
    assert [values.tolist() for values in ranked] == [[0, 1], [2, 3]]
    selected = cycle_ranked_indices(
        ranked, count_per_class=4, cycle_size=2
    )
    assert selected.tolist() == [[0, 1, 0, 1], [2, 3, 2, 3]]


def test_rded_style_qwen_layout_uses_ten_mosaics_for_ipc40():
    instance = object.__new__(get_method("dm_qwen_vl_oracle_centroid"))
    instance.input_layout = "same_class_mosaic"
    instance.mosaic_factor = 2
    images = torch.zeros(40, 3, 32, 32)
    qwen_inputs = instance._qwen_inputs(images)
    assert tuple(qwen_inputs.shape) == (10, 3, 64, 64)


def test_qwen_smoke_builds_the_configured_mosaic_layout():
    from scripts.smoke_qwen_vl_adapter import _layout_batch

    class Dataset:
        def __init__(self):
            self._bulk_raw = np.zeros((80, 32, 32, 3), dtype=np.uint8)
            self._bulk_layout = "nhwc"
            self._bulk_mean = (0.0, 0.0, 0.0)
            self._bulk_std = (1.0, 1.0, 1.0)
            self.targets = torch.tensor([0] * 40 + [1] * 40)

        def __len__(self):
            return 80

    batch = _layout_batch(
        Dataset(),
        2,
        10,
        input_layout="same_class_mosaic",
        mosaic_factor=2,
    )
    assert tuple(batch.shape) == (10, 3, 64, 64)


def test_initialization_cache_signature_binds_target_layout_and_centroids():
    cls = get_method("dm_qwen_vl_oracle_centroid")
    instance = object.__new__(cls)
    instance.cfg = load_method_config("dm_qwen_vl_oracle_centroid")
    instance.input_layout = "single"
    instance.mosaic_factor = 1
    instance.num_classes = 2
    instance.test_centroids = torch.nn.functional.normalize(torch.ones(2, 4), dim=1)
    instance.test_dataset_fingerprint = "a" * 64
    instance.input_mean = (0.0, 0.0, 0.0)
    instance.input_std = (1.0, 1.0, 1.0)
    instance.dst_train = [None] * 4
    instance.embedder = SimpleNamespace(provenance=lambda: {"adapter_sha256": "b" * 64})
    images = torch.zeros(4, 3, 2, 2)
    labels = torch.tensor([0, 0, 1, 1])
    single = instance._initialization_metadata(images, labels)
    instance.input_layout = "same_class_mosaic"
    instance.mosaic_factor = 2
    mosaic = instance._initialization_metadata(images, labels)
    assert single["cache_schema_version"] == 2
    assert single["target_input_layout"] == "single"
    assert mosaic["target_input_layout"] == "same_class_mosaic"
    assert single != mosaic


class _FakeProcessor:
    image_processor = SimpleNamespace(
        image_mean=[0.5, 0.5, 0.5], image_std=[0.5, 0.5, 0.5]
    )

    def apply_chat_template(self, conversations, add_generation_prompt, tokenize=False):
        return ["<image>"] * len(conversations)

    def __call__(self, **kwargs):
        batch = len(kwargs["images"])
        return {
            "input_ids": torch.zeros(batch, 2, dtype=torch.long),
            "attention_mask": torch.ones(batch, 2, dtype=torch.long),
            "image_grid_thw": torch.tensor([[1, 2, 2]] * batch, dtype=torch.long),
            "pixel_values": torch.zeros(batch * 4, 3, 16, 16),
        }


class _FlatPatchProcessor(_FakeProcessor):
    image_processor = SimpleNamespace(
        image_mean=[0.0, 0.0, 0.0],
        image_std=[1.0, 1.0, 1.0],
        patch_size=2,
        temporal_patch_size=2,
        merge_size=2,
    )

    def __call__(self, **kwargs):
        batch = len(kwargs["images"])
        return {
            "input_ids": torch.zeros(batch, 2, dtype=torch.long),
            "attention_mask": torch.ones(batch, 2, dtype=torch.long),
            "image_grid_thw": torch.tensor([[1, 2, 2]] * batch, dtype=torch.long),
            "pixel_values": torch.zeros(batch * 4, 24),
        }


class _FakeModel(torch.nn.Module):
    def forward(self, input_ids, attention_mask, image_grid_thw, pixel_values):
        batch = input_ids.shape[0]
        features = pixel_values.view(batch, 4, 3, 16, 16).mean(dim=(1, 3, 4))
        # Produce a non-degenerate four-dimensional representation from RGB.
        hidden = torch.stack(
            [features[:, 0], features[:, 1], features[:, 2], features.sum(dim=1)], dim=-1
        )
        hidden = hidden.unsqueeze(1).expand(batch, 2, 4)
        return SimpleNamespace(last_hidden_state=hidden)


def test_qwen_adapter_keeps_synthetic_input_gradient():
    embedder = QwenVLEmbedder(
        "fake", "cpu", output_dim=4, model=_FakeModel(), processor=_FakeProcessor()
    )
    images = torch.rand(2, 3, 32, 32, requires_grad=True)
    embeddings = embedder(images)
    assert tuple(embeddings.shape) == (2, 4)
    assert torch.isfinite(embeddings).all()
    embeddings.square().sum().backward()
    assert images.grad is not None
    assert torch.isfinite(images.grad).all()
    assert float(images.grad.abs().sum()) > 0.0
    assert all(parameter.grad is None for parameter in embedder.model.parameters())


def test_qwen_patch_order_matches_official_spatial_merge_layout():
    embedder = QwenVLEmbedder(
        "fake",
        "cpu",
        output_dim=4,
        input_mean=(0.0, 0.0, 0.0),
        input_std=(1.0, 1.0, 1.0),
        model=_FakeModel(),
        processor=_FlatPatchProcessor(),
    )
    image = torch.arange(3 * 4 * 4, dtype=torch.float32).reshape(1, 3, 4, 4)
    metadata = embedder._metadata(1)

    actual = embedder._differentiable_pixels(image, metadata)
    expected = (
        image.reshape(1, 3, 1, 2, 2, 1, 2, 2)
        .permute(0, 2, 5, 3, 6, 1, 4, 7)
        .unsqueeze(6)
        .expand(-1, -1, -1, -1, -1, -1, 2, -1, -1)
        .reshape(4, 24)
    )
    torch.testing.assert_close(actual, expected)


def test_qwen_same_size_canvas_skips_redundant_bicubic_and_keeps_gradient():
    embedder = QwenVLEmbedder(
        "fake",
        "cpu",
        output_dim=4,
        input_mean=(0.0, 0.0, 0.0),
        input_std=(1.0, 1.0, 1.0),
        model=_FakeModel(),
        processor=_FlatPatchProcessor(),
    )
    metadata = embedder._metadata(1, 4, 4)
    embedder._injected_backend = False

    def forbidden_resize(*_args, **_kwargs):
        raise AssertionError("same-size Qwen input must not call bicubic resize")

    embedder._pillow_bicubic_resize_ste = forbidden_resize
    image = torch.linspace(0.0, 1.0, 3 * 4 * 4).reshape(1, 3, 4, 4)
    image.requires_grad_(True)
    actual = embedder._differentiable_pixels(image, metadata)
    quantized = torch.round(image.detach() * 255.0) / 255.0
    expected = (
        quantized.reshape(1, 3, 1, 2, 2, 1, 2, 2)
        .permute(0, 2, 5, 3, 6, 1, 4, 7)
        .unsqueeze(6)
        .expand(-1, -1, -1, -1, -1, -1, 2, -1, -1)
        .reshape(4, 24)
    )
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
    actual.square().sum().backward()
    assert image.grad is not None and float(image.grad.abs().sum()) > 0.0


def test_pillow_bicubic_ste_is_pixel_exact_and_keeps_input_gradient():
    image_module = pytest.importorskip("PIL.Image")
    values = torch.arange(3 * 4 * 4, dtype=torch.float32).reshape(1, 3, 4, 4)
    values = (values / values.max()).requires_grad_(True)
    actual = QwenVLEmbedder._pillow_bicubic_resize_ste(values, 8, 8)
    source = (values.detach()[0].permute(1, 2, 0).numpy() * 255.0).round().astype("uint8")
    expected = torch.from_numpy(
        np.asarray(
            image_module.fromarray(source, mode="RGB").resize(
                (8, 8), resample=image_module.Resampling.BICUBIC
            )
        ).copy()
    ).permute(2, 0, 1).unsqueeze(0).to(torch.float32) / 255.0
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
    actual.square().sum().backward()
    assert values.grad is not None and torch.isfinite(values.grad).all()
    assert float(values.grad.abs().sum()) > 0.0
