"""cls_loss（跨架构分类质心判别）测试：损失单元、严格配置、蒸馏冒烟。

风格与 tests/test_capm.py 一致：玩具数据集 + 显式写盘的 MLP checkpoint 池，
CPU 上跑 2-3 次迭代。
"""

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset

from loss.capm import classification_ce_loss, classification_cos_margin_loss
from method.capm import CAPMDistiller
from model.embedder_pool import EmbedderPool
from model.nets import get_net
from utils.capm_targets import precompute_targets
from utils.config import ConfigError, load_method_config

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config" / "methods"


# ---------------------------------------------------------------------------
# 损失单元测试
# ---------------------------------------------------------------------------


def test_classification_ce_loss_matches_torch():
    generator = torch.Generator().manual_seed(0)
    logits = torch.randn(5, 3, generator=generator, requires_grad=True)
    labels = torch.tensor([0, 1, 2, 1, 0])
    loss = classification_ce_loss(logits, labels)
    assert torch.equal(loss, F.cross_entropy(logits, labels))
    loss.backward()
    assert logits.grad is not None
    assert logits.grad.abs().sum() > 0


def test_cos_margin_loss_is_zero_when_true_class_leads_by_margin():
    # 真类余弦=1、他类=0，领先 1.0 >= margin：mask 正确时 loss 恰为 0；
    # 若真类未被 mask（max 取到真类自身），loss 会是 margin 而非 0。
    features = torch.tensor([[1.0, 0.0], [0.0, 1.0]], requires_grad=True)
    fc_weight = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    labels = torch.tensor([0, 1])
    loss = classification_cos_margin_loss(features, fc_weight, labels, margin=0.2)
    assert loss.item() == 0.0


def test_cos_margin_loss_is_positive_when_true_class_does_not_lead():
    # 真类余弦=0、他类=1：loss = relu(margin + 1 - 0) = margin + 1。
    features = torch.tensor([[1.0, 0.0]], requires_grad=True)
    fc_weight = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    labels = torch.tensor([0])
    loss = classification_cos_margin_loss(features, fc_weight, labels, margin=0.2)
    assert torch.isclose(loss, torch.tensor(1.2), rtol=1e-6)
    loss.backward()
    assert features.grad is not None
    assert features.grad.abs().sum() > 0


def test_cos_margin_loss_exact_value_and_true_class_masked():
    # f0=[0.6,0.8]（真类0：cos=0.6，他类1：cos=0.8）→ relu(0.2+0.8-0.6)=0.4
    # f1=[0.8,0.6]（真类1：cos=0.6，他类0：cos=0.8）→ 0.4；mean=0.4。
    features = torch.tensor([[3.0, 4.0], [4.0, 3.0]])
    fc_weight = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    labels = torch.tensor([0, 1])
    loss = classification_cos_margin_loss(features, fc_weight, labels, margin=0.2)
    assert torch.isclose(loss, torch.tensor(0.4), rtol=1e-6)


def test_cos_margin_loss_requires_positive_margin():
    with pytest.raises(ValueError, match="margin"):
        classification_cos_margin_loss(
            torch.randn(2, 3), torch.randn(2, 3), torch.tensor([0, 1]), margin=0.0
        )


# ---------------------------------------------------------------------------
# 严格配置
# ---------------------------------------------------------------------------


def test_cls_recipes_strict_merge():
    for name, mode in (
        ("capm_cifar10_ipc10_hdbscan_clsce.yaml", "ce"),
        ("capm_cifar10_ipc10_hdbscan_clsmargin.yaml", "cos_margin"),
    ):
        cfg = load_method_config("capm", user_config=str(CONFIG_DIR / name))
        assert cfg["cls_loss"]["enabled"] is True
        assert cfg["cls_loss"]["mode"] == mode
        assert cfg["cls_loss"]["lambda_cls"] == 1.0
        assert cfg["cls_loss"]["margin"] == 0.2
        assert cfg["cls_loss"]["balance"]["enabled"] is True
        assert cfg["cls_loss"]["balance"]["mode"] == "ema_tanh"
    # 既有配方不声明 cls_loss：合并后取默认全集，保持关闭。
    cfg = load_method_config(
        "capm", user_config=str(CONFIG_DIR / "capm_cifar10_ipc10_hdbscan.yaml")
    )
    assert cfg["cls_loss"]["enabled"] is False


def test_cls_loss_misspelled_key_rejected(tmp_path):
    typo_top = tmp_path / "typo_top.yaml"
    typo_top.write_text("cls_los:\n  enabled: true\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_method_config("capm", user_config=str(typo_top))

    typo_nested = tmp_path / "typo_nested.yaml"
    typo_nested.write_text("cls_loss:\n  margn: 0.3\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_method_config("capm", user_config=str(typo_nested))

    typo_balance = tmp_path / "typo_balance.yaml"
    typo_balance.write_text(
        "cls_loss:\n  balance:\n    ema_decays: 0.99\n", encoding="utf-8"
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


def _pool(tmp_path) -> EmbedderPool:
    checkpoint_root = Path(tmp_path) / "embedders" / "Tiny"
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(7)
    net = get_net("MLP", channel=3, num_classes=2, im_size=(32, 32))
    for epoch in (1, 2):
        torch.save({"state_dict": net.state_dict()}, checkpoint_root / f"MLP_epoch{epoch}.pt")
    return EmbedderPool(
        ["MLP"],
        [1, 2],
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


def _cls_cfg(mode: str, iterations: int = 3) -> dict:
    cfg = _cfg(iterations)
    cfg["cls_loss"] = {
        "enabled": True,
        "mode": mode,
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


def _build_distiller(cfg, tmp_path):
    dataset = _dataset()
    pool = _pool(tmp_path)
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


@pytest.mark.parametrize("mode", ["ce", "cos_margin"])
def test_capm_cls_loss_smoke(tmp_path, mode):
    distiller = _build_distiller(_cls_cfg(mode), tmp_path)
    _, history = distiller.run(str(tmp_path / f"cls_{mode}_run"))
    assert len(history) == 3
    assert all("l_cls" in record and "l_cls_raw" in record for record in history)
    assert all("cls_balance_cls_ema" in record for record in history)
    for record in history:
        assert torch.isfinite(torch.tensor(record["loss"]))
        assert torch.isfinite(torch.tensor(record["l_cls"]))
        assert torch.isfinite(torch.tensor(record["l_cls_raw"]))


def test_capm_cls_loss_smoke_local_diffaug_recomputes_augmentation(tmp_path):
    """local DiffAugment 下 cls 分支与 NP 一样按 augment_seeds 走 _augment_synthetic。"""
    cfg = _cls_cfg("ce", iterations=2)
    cfg["dsa"] = True
    cfg["diffaug_impl"] = "local"
    distiller = _build_distiller(cfg, tmp_path)
    _, history = distiller.run(str(tmp_path / "cls_local_run"))
    assert len(history) == 2
    assert all("l_cls" in record for record in history)
    assert all(torch.isfinite(torch.tensor(record["l_cls"])) for record in history)


def test_capm_cls_loss_disabled_records_no_cls_keys(tmp_path):
    distiller = _build_distiller(_cfg(iterations=2), tmp_path)
    _, history = distiller.run(str(tmp_path / "cls_disabled_run"))
    assert len(history) == 2
    assert all("l_cls" not in record for record in history)
    assert all("l_cls_raw" not in record for record in history)
    assert all("cls_balance_cls_ema" not in record for record in history)


def test_capm_cls_loss_rejects_invalid_config(tmp_path):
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

    bad_mode = _cls_cfg("arcface")
    with pytest.raises(ValueError, match="cls_loss.mode"):
        build(bad_mode)

    bad_lambda = _cls_cfg("ce")
    bad_lambda["cls_loss"]["lambda_cls"] = 0.0
    with pytest.raises(ValueError, match="cls_loss.lambda_cls"):
        build(bad_lambda)

    bad_margin = _cls_cfg("cos_margin")
    bad_margin["cls_loss"]["margin"] = -0.1
    with pytest.raises(ValueError, match="cls_loss.margin"):
        build(bad_margin)

    bad_balance_mode = _cls_cfg("ce")
    bad_balance_mode["cls_loss"]["balance"]["mode"] = "none"
    with pytest.raises(ValueError, match="cls_loss.balance.mode"):
        build(bad_balance_mode)

    bad_decay = _cls_cfg("ce")
    bad_decay["cls_loss"]["balance"]["ema_decay"] = 1.0
    with pytest.raises(ValueError, match="cls_loss.balance.ema_decay"):
        build(bad_decay)


# ---------------------------------------------------------------------------
# normalize_features（ce 的单位球面线性判别开关）
# ---------------------------------------------------------------------------


def test_cls_loss_default_config_declares_normalize_features():
    cfg = load_method_config("capm")
    assert cfg["cls_loss"]["normalize_features"] is False


def test_capm_cls_ce_normalize_features_scale_invariant(tmp_path):
    """normalize 开启时 ce 对 raw 特征整体缩放不变（f 与 3f 同 loss）。"""
    cfg = _cls_cfg("ce", iterations=1)
    cfg["cls_loss"]["normalize_features"] = True
    distiller = _build_distiller(cfg, tmp_path)
    view = next(iter(distiller.pool.nets))
    pool = distiller.pool
    original_forward_embed = pool.forward_embed

    # 把池的 forward_embed 包成 3 倍缩放：normalize 开启时归一化先消掉模长，
    # loss 不变；关闭时 logits 同步放大 3 倍，CE 必然改变（对照，证明缩放生效）。
    loss = distiller._cls_class_loss(view, 0)
    pool.forward_embed = lambda net, images: original_forward_embed(net, images) * 3.0
    try:
        scaled_loss = distiller._cls_class_loss(view, 0)
    finally:
        pool.forward_embed = original_forward_embed
    torch.testing.assert_close(scaled_loss, loss, rtol=1e-5, atol=1e-6)

    distiller.cls_normalize_features = False
    plain_loss = distiller._cls_class_loss(view, 0)
    pool.forward_embed = lambda net, images: original_forward_embed(net, images) * 3.0
    try:
        plain_scaled_loss = distiller._cls_class_loss(view, 0)
    finally:
        pool.forward_embed = original_forward_embed
    assert not torch.isclose(plain_scaled_loss, plain_loss, rtol=1e-4, atol=1e-7)


def test_capm_cls_loss_rejects_nonbool_normalize_features(tmp_path):
    cfg = _cls_cfg("ce", iterations=1)
    cfg["cls_loss"]["normalize_features"] = "yes"
    with pytest.raises(ValueError, match="cls_loss.normalize_features"):
        _build_distiller(cfg, tmp_path)
