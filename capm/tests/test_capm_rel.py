"""rel_loss（跨视角关系一致性 / Gram 对齐）测试：损失单元、严格配置、蒸馏冒烟。

风格与 tests/test_capm_cls.py 一致：玩具数据集 + 显式写盘的 MLP checkpoint 池，
CPU 上跑 2-3 次迭代。
"""

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset

from loss.capm import relational_gram_loss
from method.capm import CAPMDistiller
from model.embedder_pool import EmbedderPool
from model.nets import get_net
from utils.capm_targets import precompute_targets
from utils.config import ConfigError, load_method_config

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config" / "methods"


# ---------------------------------------------------------------------------
# 损失单元测试
# ---------------------------------------------------------------------------


def test_relational_gram_loss_identical_inputs_give_zero():
    features = torch.randn(6, 8)
    loss = relational_gram_loss(features, features.clone())
    assert loss.item() == 0.0


def test_relational_gram_loss_positive_for_independent_features():
    generator = torch.Generator().manual_seed(0)
    features_a = torch.randn(6, 8, generator=generator, requires_grad=True)
    # 两视角特征维度可以不同（Gram 对齐在余弦空间比较 [N, N] 结构）。
    features_b = torch.randn(6, 16, generator=generator)
    loss = relational_gram_loss(features_a, features_b)
    assert loss.item() > 0
    loss.backward()
    assert features_a.grad is not None
    assert features_a.grad.abs().sum() > 0


def test_relational_gram_loss_scale_invariant():
    # 余弦性质：任一视角整体缩放不改变 Gram，loss 不变。
    generator = torch.Generator().manual_seed(1)
    features_a = torch.randn(5, 8, generator=generator)
    features_b = torch.randn(5, 4, generator=generator)
    base = relational_gram_loss(features_a, features_b)
    scaled = relational_gram_loss(features_a * 3.0, features_b * 0.5)
    torch.testing.assert_close(scaled, base, rtol=1e-5, atol=1e-7)


def test_relational_gram_loss_matches_manual_gram():
    # G_a = I（两行正交）；G_b = [[1, 1/sqrt(2)], [1/sqrt(2), 1]]；
    # diff 平方和 = 2 * (1/2) = 1，mean = 1/4。
    features_a = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
    features_b = torch.tensor([[2.0, 0.0], [1.0, 1.0]])
    loss = relational_gram_loss(features_a, features_b)
    assert torch.isclose(loss, torch.tensor(0.25), rtol=1e-6)
    norm_a = F.normalize(features_a, dim=-1)
    norm_b = F.normalize(features_b, dim=-1)
    expected = ((norm_a @ norm_a.T) - (norm_b @ norm_b.T)).square().mean()
    assert torch.equal(loss, expected)


def test_relational_gram_loss_rejects_sample_count_mismatch():
    with pytest.raises(ValueError, match="same number of samples"):
        relational_gram_loss(torch.randn(4, 8), torch.randn(5, 8))


def test_relational_gram_loss_rejects_non_2d():
    with pytest.raises(ValueError, match="two-dimensional"):
        relational_gram_loss(torch.randn(4, 4, 4), torch.randn(4, 4, 4))
    with pytest.raises(ValueError, match="two-dimensional"):
        relational_gram_loss(torch.randn(8), torch.randn(8))


def test_relational_gram_loss_rejects_empty():
    with pytest.raises(ValueError, match="non-empty"):
        relational_gram_loss(torch.empty(0, 8), torch.empty(0, 8))


# ---------------------------------------------------------------------------
# 严格配置
# ---------------------------------------------------------------------------


def test_rel_recipe_strict_merge():
    cfg = load_method_config(
        "capm", user_config=str(CONFIG_DIR / "capm_cifar10_ipc10_hdbscan_rel.yaml")
    )
    assert cfg["rel_loss"]["enabled"] is True
    assert cfg["rel_loss"]["lambda_rel"] == 1.0
    assert cfg["rel_loss"]["pairs_per_step"] == 1
    assert cfg["rel_loss"]["balance"]["enabled"] is True
    assert cfg["rel_loss"]["balance"]["mode"] == "ema_tanh"
    # 默认全集与既有配方不声明 rel_loss：合并后取默认节，保持关闭。
    assert load_method_config("capm")["rel_loss"]["enabled"] is False
    cfg = load_method_config(
        "capm", user_config=str(CONFIG_DIR / "capm_cifar10_ipc10_hdbscan.yaml")
    )
    assert cfg["rel_loss"]["enabled"] is False


def test_rel_loss_misspelled_key_rejected(tmp_path):
    typo_top = tmp_path / "typo_top.yaml"
    typo_top.write_text("rel_los:\n  enabled: true\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_method_config("capm", user_config=str(typo_top))

    typo_nested = tmp_path / "typo_nested.yaml"
    typo_nested.write_text("rel_loss:\n  pairs_per_stepp: 2\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_method_config("capm", user_config=str(typo_nested))

    typo_balance = tmp_path / "typo_balance.yaml"
    typo_balance.write_text(
        "rel_loss:\n  balance:\n    ema_decays: 0.99\n", encoding="utf-8"
    )
    with pytest.raises(ConfigError):
        load_method_config("capm", user_config=str(typo_balance))


# ---------------------------------------------------------------------------
# 蒸馏冒烟（玩具 MLP 池，CPU）
# ---------------------------------------------------------------------------


def _dataset() -> TensorDataset:
    torch.manual_seed(4)
    images = torch.randn(16, 3, 32, 32)
    labels = torch.tensor([0] * 8 + [1] * 8)
    dataset = TensorDataset(images, labels)
    dataset.targets = labels
    return dataset


def _pool(tmp_path, epochs=(1, 2)) -> EmbedderPool:
    checkpoint_root = Path(tmp_path) / "embedders" / "Tiny"
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(7)
    net = get_net("MLP", channel=3, num_classes=2, im_size=(32, 32))
    for epoch in epochs:
        torch.save({"state_dict": net.state_dict()}, checkpoint_root / f"MLP_epoch{epoch}.pt")
    return EmbedderPool(
        ["MLP"],
        list(epochs),
        str(Path(tmp_path) / "embedders"),
        "Tiny",
        channel=3,
        num_classes=2,
        im_size=(32, 32),
        device="cpu",
    )


def _targets(root, dataset, pool):
    return precompute_targets(
        pool,
        dataset,
        num_classes=2,
        ipc=2,
        batch_size=4,
        kmeans_iterations=3,
        seed=0,
        cache_path=str(Path(root) / "prototypes.pt"),
        dataset_name="Tiny",
    )


def _cfg(iterations: int = 3) -> dict:
    return {
        "seed": 0,
        "ipc": 2,
        "lambda_np": 1.0,
        "initialization": {
            "target_arch": "MLP",
            "target_checkpoint_epoch": 1,
        },
        "distill": {
            "iterations": iterations,
            "image_lr": 0.1,
            "log_interval": 1,
            "save_interval": iterations,
        },
    }


def _rel_cfg(iterations: int = 3, pairs_per_step: int = 1) -> dict:
    cfg = _cfg(iterations)
    cfg["rel_loss"] = {
        "enabled": True,
        "lambda_rel": 1.0,
        "pairs_per_step": pairs_per_step,
        "balance": {
            "enabled": True,
            "mode": "ema_tanh",
            "ema_decay": 0.99,
            "cap_multiplier": 3.0,
            "eps": 1e-8,
        },
    }
    return cfg


def _build_distiller(cfg, tmp_path, epochs=(1, 2)):
    dataset = _dataset()
    pool = _pool(tmp_path, epochs=epochs)
    targets = _targets(tmp_path, dataset, pool)
    return CAPMDistiller(
        cfg,
        pool,
        targets,
        dataset,
        channel=3,
        num_classes=2,
        im_size=(32, 32),
        device="cpu",
    )


def test_capm_rel_loss_smoke(tmp_path):
    distiller = _build_distiller(_rel_cfg(), tmp_path)
    _, history = distiller.run(str(tmp_path / "rel_run"))
    assert len(history) == 3
    assert all("l_rel" in record and "l_rel_raw" in record for record in history)
    assert all("rel_balance_rel_ema" in record for record in history)
    for record in history:
        assert torch.isfinite(torch.tensor(record["loss"]))
        assert torch.isfinite(torch.tensor(record["l_rel"]))
        assert torch.isfinite(torch.tensor(record["l_rel_raw"]))


def test_capm_rel_loss_smoke_two_pairs(tmp_path):
    # pairs_per_step=2 需要 4 个互异视角；验证无放回采样下多对 Gram 对齐正常。
    distiller = _build_distiller(
        _rel_cfg(iterations=2, pairs_per_step=2), tmp_path, epochs=(1, 2, 3, 4)
    )
    _, history = distiller.run(str(tmp_path / "rel_two_pairs_run"))
    assert len(history) == 2
    assert all("l_rel" in record for record in history)
    assert all(torch.isfinite(torch.tensor(record["l_rel"])) for record in history)


def test_capm_rel_loss_smoke_local_diffaug_recomputes_augmentation(tmp_path):
    """local DiffAugment 下 rel 分支与 NP/cls 一样按 augment_seeds 走 _augment_synthetic。"""
    cfg = _rel_cfg(iterations=2)
    cfg["dsa"] = True
    cfg["diffaug_impl"] = "local"
    distiller = _build_distiller(cfg, tmp_path)
    _, history = distiller.run(str(tmp_path / "rel_local_run"))
    assert len(history) == 2
    assert all("l_rel" in record for record in history)
    assert all(torch.isfinite(torch.tensor(record["l_rel"])) for record in history)


def test_capm_rel_loss_disabled_records_no_rel_keys(tmp_path):
    distiller = _build_distiller(_cfg(iterations=2), tmp_path)
    _, history = distiller.run(str(tmp_path / "rel_disabled_run"))
    assert len(history) == 2
    assert all("l_rel" not in record for record in history)
    assert all("l_rel_raw" not in record for record in history)
    assert all("rel_balance_rel_ema" not in record for record in history)


def test_capm_rel_loss_rejects_invalid_config(tmp_path):
    dataset = _dataset()
    pool = _pool(tmp_path)
    targets = _targets(tmp_path, dataset, pool)

    def build(cfg):
        return CAPMDistiller(
            cfg,
            pool,
            targets,
            dataset,
            channel=3,
            num_classes=2,
            im_size=(32, 32),
            device="cpu",
        )

    bad_lambda = _rel_cfg()
    bad_lambda["rel_loss"]["lambda_rel"] = 0.0
    with pytest.raises(ValueError, match="rel_loss.lambda_rel"):
        build(bad_lambda)

    bad_pairs = _rel_cfg()
    bad_pairs["rel_loss"]["pairs_per_step"] = 0
    with pytest.raises(ValueError, match="rel_loss.pairs_per_step"):
        build(bad_pairs)

    # 2 对互异视角需要 4 个视角，玩具池只有 2 个：结构性违约，直接报错。
    too_many_pairs = _rel_cfg(pairs_per_step=2)
    with pytest.raises(ValueError, match="pool views"):
        build(too_many_pairs)

    bad_balance_mode = _rel_cfg()
    bad_balance_mode["rel_loss"]["balance"]["mode"] = "none"
    with pytest.raises(ValueError, match="rel_loss.balance.mode"):
        build(bad_balance_mode)

    bad_decay = _rel_cfg()
    bad_decay["rel_loss"]["balance"]["ema_decay"] = 1.0
    with pytest.raises(ValueError, match="rel_loss.balance.ema_decay"):
        build(bad_decay)

    bad_cap = _rel_cfg()
    bad_cap["rel_loss"]["balance"]["cap_multiplier"] = 0.0
    with pytest.raises(ValueError, match="rel_loss.balance.cap_multiplier"):
        build(bad_cap)


# ---------------------------------------------------------------------------
# clsmargin 基 + rel_loss 组合（DM+NP+CLS[cos_margin]+REL 四项）
# ---------------------------------------------------------------------------


def test_clsmargin_rel_recipe_strict_merge():
    cfg = load_method_config(
        "capm",
        user_config=str(CONFIG_DIR / "capm_cifar10_ipc10_hdbscan_clsmargin_rel.yaml"),
    )
    assert cfg["cls_loss"]["enabled"] is True
    assert cfg["cls_loss"]["mode"] == "cos_margin"
    assert cfg["cls_loss"]["lambda_cls"] == 1.0
    assert cfg["cls_loss"]["margin"] == 0.2
    assert cfg["cls_loss"]["balance"]["enabled"] is True
    assert cfg["rel_loss"]["enabled"] is True
    assert cfg["rel_loss"]["lambda_rel"] == 1.0
    assert cfg["rel_loss"]["pairs_per_step"] == 1
    assert cfg["rel_loss"]["balance"]["enabled"] is True


def _cls_rel_cfg(iterations: int = 3) -> dict:
    cfg = _rel_cfg(iterations)
    cfg["cls_loss"] = {
        "enabled": True,
        "mode": "cos_margin",
        "lambda_cls": 1.0,
        "margin": 0.2,
        "balance": {
            "enabled": True,
            "mode": "ema_tanh",
            "ema_decay": 0.99,
            "cap_multiplier": 3.0,
            "eps": 1e-8,
        },
    }
    return cfg


def test_capm_cls_rel_loss_smoke(tmp_path):
    """clsmargin 基上叠加 rel_loss：两项同开时四类日志键齐全、数值有限，
    且 iter1（balancer 尚未生效，balanced==raw）总损失恰为四项之和。"""
    distiller = _build_distiller(_cls_rel_cfg(), tmp_path)
    _, history = distiller.run(str(tmp_path / "cls_rel_run"))
    assert len(history) == 3
    for record in history:
        assert "l_cls" in record and "l_cls_raw" in record
        assert "cls_balance_cls_ema" in record
        assert "l_rel" in record and "l_rel_raw" in record
        assert "rel_balance_rel_ema" in record
        for key in ("loss", "l_dm", "l_np", "l_cls", "l_rel"):
            assert torch.isfinite(torch.tensor(record[key]))
    first = history[0]
    assert first["l_cls"] == first["l_cls_raw"]
    assert first["l_rel"] == first["l_rel_raw"]
    expected = first["l_dm"] + first["l_np"] + first["l_cls"] + first["l_rel"]
    assert first["loss"] == pytest.approx(expected, rel=1e-12, abs=1e-12)
