from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import pytest
import torch
from torchvision.transforms import InterpolationMode, RandomResizedCrop
from torchvision.transforms import functional as tv_functional

import method  # noqa: F401
from method.distribution_matching import DMGlobalMean
from method.rded import (
    _rded_position_major_mix,
    _square_random_resized_crop,
    synthesize_rded,
)
from model.rded_observer import RDEDConvNetObserver, load_rded_observer_checkpoint
from registry import get_method, method_kind
from utils.config import load_method_config, load_np_config
from utils import evaluate
from utils.rded_evaluate import (
    _jpeg_roundtrip,
    _parameter_groups,
    evaluate_rded_paper_protocol,
)


class _TinyBulkDataset:
    def __init__(self, raw: np.ndarray, labels: list[int]):
        self._bulk_raw = raw
        self._bulk_layout = "nhwc"
        self._bulk_mean = (0.0, 0.0, 0.0)
        self._bulk_std = (1.0, 1.0, 1.0)
        self.targets = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        image = torch.as_tensor(self._bulk_raw[index]).permute(2, 0, 1).float() / 255.0
        return image, int(self.targets[index])


def test_second_meeting_methods_and_configs_are_registered():
    for name in ("rded", "dm_rded", "dm_global_mean"):
        assert method_kind(name) == "distiller"
        assert get_method(name) is not None
        assert load_method_config(name)["dataset"] == "CIFAR10"


def test_train_cluster_np_config_is_training_only_and_kmeans():
    main = load_method_config("dm")
    cfg = load_np_config(
        str(Path(__file__).resolve().parents[1] / "config" / "np_kmeans_greedy.yaml"),
        main,
        overrides=["lambda_np=5.0"],
    )
    assert cfg["precompute"]["cluster_method"] == "kmeans"
    assert cfg["prototype_matching"] == "greedy"
    assert cfg["lambda_np"] == 5.0
    assert "test" not in cfg["precompute"]["cache_path"].lower()


def test_rded_position_major_mix_matches_official_tile_order():
    patches = torch.arange(8.0).view(8, 1, 1, 1)
    mixed = _rded_position_major_mix(
        patches,
        ipc=2,
        factor=2,
        output_size=(2, 2),
    )
    torch.testing.assert_close(
        mixed,
        torch.tensor(
            [
                [[[0.0, 2.0], [4.0, 6.0]]],
                [[[1.0, 3.0], [5.0, 7.0]]],
            ]
        ),
    )


def test_rded_crop_is_deterministic_for_an_explicit_generator():
    image = torch.arange(3 * 8 * 8, dtype=torch.float32).reshape(3, 8, 8)
    crop_a = _square_random_resized_crop(
        image,
        output_size=4,
        scale=(0.25, 1.0),
        generator=torch.Generator().manual_seed(7),
    )
    crop_b = _square_random_resized_crop(
        image,
        output_size=4,
        scale=(0.25, 1.0),
        generator=torch.Generator().manual_seed(7),
    )
    torch.testing.assert_close(crop_a, crop_b)
    assert tuple(crop_a.shape) == (3, 4, 4)


def test_rded_crop_matches_released_random_resized_crop_rng_stream():
    image = torch.arange(3 * 8 * 8, dtype=torch.float32).reshape(3, 8, 8)
    torch.manual_seed(19)
    top, left, height, width = RandomResizedCrop.get_params(
        image, scale=(0.25, 1.0), ratio=(1.0, 1.0)
    )
    expected = tv_functional.resized_crop(
        image,
        top,
        left,
        height,
        width,
        [4, 4],
        interpolation=InterpolationMode.BILINEAR,
        antialias=True,
    )
    actual = _square_random_resized_crop(
        image,
        output_size=4,
        scale=(0.25, 1.0),
        generator=torch.Generator().manual_seed(19),
    )
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)


def test_rded_checkpoint_loader_is_strict_and_explicit(tmp_path):
    model = RDEDConvNetObserver(num_classes=2)
    path = tmp_path / "observer.pt"
    torch.save({"model": model.state_dict()}, path)
    loaded = RDEDConvNetObserver(num_classes=2)
    provenance = load_rded_observer_checkpoint(loaded, str(path), state_key="model")
    assert provenance["state_key"] == "model"
    assert len(provenance["checkpoint_sha256"]) == 64
    for expected, actual in zip(model.parameters(), loaded.parameters()):
        torch.testing.assert_close(actual, expected)

    with pytest.raises(RuntimeError, match="does not contain"):
        load_rded_observer_checkpoint(
            RDEDConvNetObserver(num_classes=2),
            str(path),
            state_key="state_dict",
        )


def test_rded_paper_helpers_preserve_exact_artifact_boundaries():
    image = torch.linspace(0.0, 1.0, 3 * 8 * 8).reshape(3, 8, 8)
    first = _jpeg_roundtrip(image)
    second = _jpeg_roundtrip(image)
    torch.testing.assert_close(first, second, rtol=0.0, atol=0.0)
    assert first.dtype == torch.float32 and tuple(first.shape) == (3, 8, 8)
    assert torch.all((0.0 <= first) & (first <= 1.0))

    model = RDEDConvNetObserver(num_classes=2)
    groups = _parameter_groups(model)
    assert len(groups) == 2 and groups[1]["weight_decay"] == 0.0
    grouped = [parameter for group in groups for parameter in group["params"]]
    assert {id(parameter) for parameter in grouped} == {
        id(parameter) for parameter in model.parameters()
    }
    formal_cfg = load_method_config("rded")
    assert formal_cfg["rded"]["jpeg_roundtrip"] is True
    assert formal_cfg["paper_eval"]["jpeg_roundtrip"] is False


def test_qwen_2b_ablation_patch_is_strictly_loadable():
    patch = (
        Path(__file__).resolve().parents[1]
        / "config"
        / "experiments"
        / "qwen_second_meeting"
        / "qwen3vl_embedding_2b.yaml"
    )
    cfg = load_method_config("dm_qwen_vl_oracle_centroid", str(patch))
    assert cfg["qwen_oracle"]["model_id"] == "Qwen/Qwen3-VL-Embedding-2B"
    assert cfg["qwen_oracle"]["output_dim"] == 2048


def test_all_second_meeting_patches_strictly_merge():
    root = Path(__file__).resolve().parents[1] / "config" / "experiments" / "qwen_second_meeting"
    method_by_patch = {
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
    assert {path.name for path in root.glob("*.yaml")} == set(method_by_patch)
    for patch_name, method_name in method_by_patch.items():
        cfg = load_method_config(method_name, str(root / patch_name))
        assert cfg["dataset"] == "CIFAR10"
    single = load_method_config(
        "dm_qwen_vl_oracle_centroid", str(root / "qwen_herding_ipc10.yaml")
    )
    mosaic = load_method_config(
        "dm_qwen_vl_oracle_centroid", str(root / "qwen_rded_mosaic_ipc40.yaml")
    )
    assert single["initialization"]["ranked_indices_cache"].endswith("_v2.pt")
    assert mosaic["initialization"]["ranked_indices_cache"].endswith("_v2.pt")
    assert (
        single["initialization"]["ranked_indices_cache"]
        != mosaic["initialization"]["ranked_indices_cache"]
    )


def test_rded_synthesis_returns_class_major_valid_images(tmp_path):
    raw = np.zeros((6, 32, 32, 3), dtype=np.uint8)
    raw[:3, :, :, 0] = np.array([40, 80, 120], dtype=np.uint8)[:, None, None]
    raw[3:, :, :, 1] = np.array([60, 100, 140], dtype=np.uint8)[:, None, None]
    dataset = _TinyBulkDataset(raw, [0, 0, 0, 1, 1, 1])
    observer = RDEDConvNetObserver(num_classes=2)
    checkpoint = tmp_path / "observer.pt"
    torch.save({"model": observer.state_dict()}, checkpoint)
    cfg = {
        "factor": 1,
        "candidate_images_per_class": 3,
        "num_crops": 2,
        "crop_scale_min": 0.5,
        "crop_scale_max": 1.0,
        "score_batch_size": 2,
        "observer": {
            "architecture": "rded_conv3_bn_official",
            "checkpoint": str(checkpoint),
            "state_key": "model",
            "input_mean": [0.485, 0.456, 0.406],
            "input_std": [0.229, 0.224, 0.225],
        },
    }
    info = {
        "channel": 3,
        "num_classes": 2,
        "im_size": [32, 32],
        "mean": [0.0, 0.0, 0.0],
        "std": [1.0, 1.0, 1.0],
    }
    result = synthesize_rded(
        dataset,
        cfg=cfg,
        dataset_info=info,
        ipc=1,
        device="cpu",
        generator=torch.Generator().manual_seed(42),
    )
    assert tuple(result.images.shape) == (2, 3, 32, 32)
    assert result.labels.tolist() == [0, 1]
    assert tuple(result.source_indices.shape) == (2, 1)
    assert torch.isfinite(result.images).all()
    assert torch.all((0.0 <= result.images) & (result.images <= 1.0))


def test_rded_paper_evaluator_cpu_smoke(tmp_path):
    torch.manual_seed(3)
    np.random.seed(3)
    raw = np.zeros((4, 32, 32, 3), dtype=np.uint8)
    raw[:2, :, :, 0] = 100
    raw[2:, :, :, 1] = 150
    test_dataset = _TinyBulkDataset(raw, [0, 0, 1, 1])
    observer = RDEDConvNetObserver(num_classes=2)
    checkpoint = tmp_path / "observer.pt"
    torch.save({"model": observer.state_dict()}, checkpoint)
    artifact = {
        "images": torch.as_tensor(raw).permute(0, 3, 1, 2).float() / 255.0,
        "labels": torch.tensor([0, 0, 1, 1]),
    }
    result = evaluate_rded_paper_protocol(
        artifact,
        test_dataset,
        dataset_mean=(0.0, 0.0, 0.0),
        dataset_std=(1.0, 1.0, 1.0),
        num_classes=2,
        im_size=(32, 32),
        observer_checkpoint=str(checkpoint),
        observer_state_key="model",
        factor=1,
        epochs=1,
        batch_size=4,
        workers=0,
        adamw_lr=0.001,
        adamw_weight_decay=0.01,
        temperature=20.0,
        cutmix_alpha=1.0,
        max_scale_crops=1.0,
        gradient_accumulation_steps=1,
        test_interval=1,
        select_after_fraction=0.8,
        jpeg_roundtrip=True,
        device="cpu",
    )
    assert result.best_epoch == 0
    assert 0.0 <= result.best_top1 <= 100.0
    assert len(result.curve) == 1 and "test_loss" in result.curve[0]


def test_global_mean_variant_concatenates_balanced_batches_once():
    instance = object.__new__(DMGlobalMean)
    instance.device = "cpu"
    instance.num_classes = 2
    captured = {}

    def fake_loss(_net, real, synthetic):
        captured["real"] = real
        captured["synthetic"] = synthetic
        return (real.mean() - synthetic.mean()).square(), synthetic

    instance._classwise_loss_with_view = fake_loss
    images = torch.tensor([[[[1.0]]], [[[3.0]]]])
    labels = torch.tensor([0, 1])
    real_by_class = {0: torch.tensor([[[[0.0]]]]), 1: torch.tensor([[[[2.0]]]])}
    loss = instance._distribution_loss(SimpleNamespace(), images, labels, real_by_class)
    assert captured["real"].flatten().tolist() == [0.0, 2.0]
    assert captured["synthetic"] is images
    torch.testing.assert_close(loss, torch.tensor(1.0))


def test_evaluator_records_train_and_test_loss_curves(monkeypatch):
    def fake_train(
        net, loader, criterion, optimizer, scheduler, device, epoch, print_freq, **kwargs
    ):
        return {"loss": float(epoch + 1), "top1": float(10 + epoch)}

    def fake_test(net, loader, criterion, device, epoch, print_freq, **kwargs):
        return {"loss": float(epoch + 2), "top1": float(20 + epoch)}

    monkeypatch.setattr(evaluate, "_train_epoch", fake_train)
    monkeypatch.setattr(evaluate, "_test_epoch", fake_test)
    dataset = torch.utils.data.TensorDataset(
        torch.zeros(2, 1), torch.zeros(2, dtype=torch.long)
    )
    history = []
    evaluate.train_net(
        torch.nn.Linear(1, 1),
        dataset,
        dataset,
        epochs=2,
        batch_size=2,
        lr=0.1,
        momentum=0.0,
        weight_decay=0.0,
        nesterov=False,
        min_lr=0.0,
        device="cpu",
        print_freq=0,
        num_workers=0,
        scheduler_type="step_half",
        test_interval=1,
        history=history,
    )
    assert [row["epoch"] for row in history] == [1, 2]
    assert all("train_loss" in row and "test_loss" in row for row in history)


def test_second_meeting_plotters_emit_expected_figures(tmp_path):
    from scripts.plot_eval_curves import _load_curve, plot_curve
    from scripts.plot_qwen_diagnostics import plot_diagnostics

    curve = [
        {
            "epoch": 1,
            "train_loss": 2.0,
            "train_top1": 20.0,
            "test_loss": 2.2,
            "test_top1": 18.0,
            "lr": 0.1,
        },
        {
            "epoch": 2,
            "train_loss": 1.5,
            "train_top1": 40.0,
            "test_loss": 1.8,
            "test_top1": 35.0,
            "lr": 0.05,
        },
    ]
    eval_plot = tmp_path / "eval.png"
    plot_curve(curve, str(eval_plot), title="test")
    assert eval_plot.is_file() and eval_plot.stat().st_size > 0
    paper_json = tmp_path / "rded_paper.json"
    paper_json.write_text(
        json.dumps(
            {"protocol": "official_rded_paper_retraining", "curve": curve}
        ),
        encoding="utf-8",
    )
    assert _load_curve(str(paper_json), "unused", 0) == curve

    history = [
        {"iter": 1, "loss": 3.0, "l_dm": 2.9, "l_qwen_oracle": 0.02},
        {"iter": 2, "loss": 2.0, "l_dm": 1.9, "l_qwen_oracle": 0.02},
    ]
    diagnostics = {
        "oracle_lambda": 5.0,
        "records": [
            {
                "iter": 1,
                "grad_cosine": -0.2,
                "centroid_class_cosines": [0.2, 0.4],
            },
            {
                "iter": 2,
                "grad_cosine": 0.3,
                "centroid_class_cosines": [0.5, 0.7],
            },
        ],
    }
    history_path = tmp_path / "history.json"
    diagnostics_path = tmp_path / "diagnostics.json"
    history_path.write_text(json.dumps(history), encoding="utf-8")
    diagnostics_path.write_text(json.dumps(diagnostics), encoding="utf-8")
    outputs = plot_diagnostics(
        str(history_path), str(diagnostics_path), str(tmp_path / "qwen")
    )
    assert len(outputs) == 3
    assert all(path.is_file() and path.stat().st_size > 0 for path in outputs)


def test_pipeline_seed_aggregator_uses_sample_standard_deviation(tmp_path):
    from scripts.aggregate_pipeline_seeds import aggregate

    paths = []
    for seed, value in zip((42, 43, 44), (48.0, 49.0, 50.0)):
        path = tmp_path / f"run_seed{seed}_ConvNet3IN_eval.json"
        path.write_text(json.dumps({"accs": {"ConvNet3IN": value}}), encoding="utf-8")
        paths.append(str(path))
    result = aggregate(paths, arch="ConvNet3IN", expected_seeds=[42, 43, 44])
    assert result["mean"] == 49.0
    assert result["sample_std"] == 1.0


def test_loss_stability_gate_rejects_non_finite_values():
    from scripts.validate_loss_stability import analyze

    result = analyze(
        [{"loss": 4.0}, {"loss": 2.0}, {"loss": 1.0}],
        field="loss",
        window=1,
        max_abs=100.0,
        max_spike_ratio=10.0,
    )
    assert result["passed"] and result["tail_to_head_ratio"] == 0.25
    with pytest.raises(FloatingPointError, match="NaN or Inf"):
        analyze(
            [{"loss": float("nan")}],
            field="loss",
            window=1,
            max_abs=100.0,
            max_spike_ratio=10.0,
        )


def test_second_meeting_queue_locks_formal_protocol():
    script = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "run_second_meeting_matrix.sh"
    ).read_text(encoding="utf-8")
    assert 'SEEDS=(42 43 44)' in script
    assert 'LAMBDAS=(5.0 1.0 0.2)' in script
    assert '[[ -n "${TMUX:-}" ]]' in script
    assert "QUEUE_GROUP=" in script and "GROUPS=" not in script
    assert "run_qwen_experiment_preflight.sh" in script
    assert "validate_run_resume.py" in script


def test_resume_validator_requires_exact_config_and_valid_artifact(tmp_path):
    from scripts.validate_run_resume import validate_resume

    cfg = load_method_config(
        "dm",
        overrides=[
            "seed=42",
            "run_tag=resume_test",
            f"paths.results_dir={tmp_path.as_posix()}",
        ],
    )
    cfg["dataset_info"] = {
        "dataset": "CIFAR10",
        "channel": 3,
        "im_size": [32, 32],
        "num_classes": 10,
        "class_names": [str(index) for index in range(10)],
        "mean": [0.5, 0.5, 0.5],
        "std": [0.5, 0.5, 0.5],
    }
    run_dir = tmp_path / "dm" / "resume_test_CIFAR10_ipc10_seed42"
    run_dir.mkdir(parents=True)
    artifact_path = run_dir / "artifact.pt"
    torch.save(
        {
            "images": torch.zeros(100, 3, 32, 32),
            "labels": torch.arange(10).repeat_interleave(10),
        },
        artifact_path,
    )
    (run_dir / "meta.json").write_text(
        json.dumps({"method": "dm", "config": cfg}),
        encoding="utf-8",
    )
    overrides = [
        "seed=42",
        "run_tag=resume_test",
        f"paths.results_dir={tmp_path.as_posix()}",
    ]
    result = validate_resume(
        method_name="dm",
        config_path=None,
        overrides=overrides,
        np_config=None,
        np_overrides=[],
        amp=False,
        artifact_path=str(artifact_path),
    )
    assert result["validated"] is True

    with pytest.raises(RuntimeError, match="does not exactly match"):
        validate_resume(
            method_name="dm",
            config_path=None,
            overrides=[*overrides, "image_momentum=0.0"],
            np_config=None,
            np_overrides=[],
            amp=False,
            artifact_path=str(artifact_path),
        )
