"""GPU 回归：per-class 循环向量化前后数值一致性。

向量化改动（method/capm.py、method/distribution_matching.py）把逐类的
conv 前向合并成大 batch、把逐类多次 backward 合并成一次。数学语义不变，
唯一差异是卷积/规约核在不同 batch 形状与累加顺序下的浮点重结合误差。
本测试用同一 seed 跑"旧版逐类循环"（测试内联的参照实现，只调用实例的
公开 helper，RNG 抽取顺序与旧 run() 完全一致）与"新版向量化 run()"，
断言 loss 轨迹与最终合成图的漂移保持在浮点噪声量级。
"""

import copy

import pytest
import torch
from torch import nn
from torch.utils.data import TensorDataset

from method.capm import CAPMDistiller
from method.common import init_syn_from_real, real_batch_per_class
from method.distribution_matching import DM
from model.embedder_pool import EmbedderPool
from model.nets import get_net
from utils.capm_targets import precompute_targets

NUM_CLASSES = 10
IMAGES_PER_CLASS = 40
IPC = 2
BATCH_REAL = 16
ITERATIONS = 25
SEED = 123
DEVICE = "cuda"

# 阈值：首步 loss 应只差批量卷积的浮点重结合（实测 ≤1e-7 相对）；
# 25 步轨迹/最终合成图经 momentum SGD 混沌放大，阈值取实测值的 20-50 倍余量。
# 注意：必须关 TF32——TF32 的 10-bit mantissa 会把批量卷积重结合噪声放大到
# 梯度相对差 ~4e-2；关掉后实测梯度相对差 ~2e-6（见 TRAJ/SYN 注释）。
ITER1_RTOL = 1e-4
ITER1_ATOL = 1e-6
TRAJ_RTOL = 1e-3   # 实测 max rel diff ≤ 2.4e-5
TRAJ_ATOL = 1e-4
SYN_NORMALIZED_TOL = 2e-2   # 实测 max|S diff|/max|S| = 2.4e-3
DM_STEP_RTOL = 1e-4   # 实测 loss rel diff ≤ 1.8e-7
DM_STEP_ATOL = 1e-5
DM_GRAD_NORMALIZED_TOL = 1e-4   # 实测 max|grad diff|/max|grad| ≤ 2.4e-6


@pytest.fixture(autouse=True)
def _deterministic_cudnn():
    """回归比较要求卷积核确定性且关闭 TF32（否则批量形状变化引入的
    重结合噪声被 TF32 放大两个数量级，淹没问题要验证的浮点一致性）。"""
    saved = (
        torch.backends.cudnn.deterministic,
        torch.backends.cudnn.benchmark,
        torch.backends.cudnn.allow_tf32,
        torch.backends.cuda.matmul.allow_tf32,
    )
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        (
            torch.backends.cudnn.deterministic,
            torch.backends.cudnn.benchmark,
            torch.backends.cudnn.allow_tf32,
            torch.backends.cuda.matmul.allow_tf32,
        ) = saved


def _dataset() -> TensorDataset:
    generator = torch.Generator().manual_seed(7)
    images = torch.randn(NUM_CLASSES * IMAGES_PER_CLASS, 3, 32, 32, generator=generator)
    labels = torch.arange(NUM_CLASSES).repeat_interleave(IMAGES_PER_CLASS)
    dataset = TensorDataset(images, labels)
    dataset.targets = labels
    return dataset


def _write_pool_checkpoints(root) -> None:
    checkpoint_root = root / "embedders" / "Toy"
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(11)
    net = get_net("ConvNet3IN", channel=3, num_classes=NUM_CLASSES, im_size=(32, 32))
    torch.save({"state_dict": net.state_dict()}, checkpoint_root / "ConvNet3IN_epoch1.pt")


def _pool(root) -> EmbedderPool:
    return EmbedderPool(
        ["ConvNet3IN"],
        [1],
        str(root / "embedders"),
        "Toy",
        channel=3,
        num_classes=NUM_CLASSES,
        im_size=(32, 32),
        device=DEVICE,
    )


def _cfg() -> dict:
    return {
        "seed": SEED,
        "ipc": IPC,
        "lambda_np": 1.0,
        "model": "ConvNet3IN",
        "init": "real",
        "dsa": True,
        "diffaug_impl": "official",
        "loss_reduction": "sum",
        "prototype_matching": "greedy",
        "np_balance": {
            "enabled": True,
            "mode": "ema_tanh",
            "ema_decay": 0.99,
            "cap_multiplier": 3.0,
            "eps": 1e-8,
        },
        "image_momentum": 0.5,
        "optimizer": "sgd",
        "distill": {
            "iterations": ITERATIONS,
            "image_lr": 0.1,
            "log_interval": ITERATIONS + 1,
            "save_interval": ITERATIONS + 1,
            "batch_real_per_class": BATCH_REAL,
        },
    }


def _run_reference(d: CAPMDistiller) -> list[dict]:
    """向量化前 run() 的迭代体：逐类 loss + 逐类 backward + 逐类 float()。

    只调用实例的公开 helper，RNG 抽取顺序（net → real batch → views →
    augment seeds）与旧实现逐一对应，因此随机流与新实现保持锁步。
    """
    history: list[dict] = []
    for iteration in range(1, d.iterations + 1):
        dm_net = d._new_dm_network()
        real_by_class = real_batch_per_class(
            d.dataset,
            d.num_classes,
            d.batch_real_per_class,
            generator=d.dm_generator,
            device=d.device,
            replacement=False,
        )
        sampled_views = d.pool.sample_views(
            d.num_classes,
            d.view_generator,
            weights=d.view_sampling_weights,
        )
        augment_seeds = [None] * d.num_classes
        if d.use_dsa and d.diffaug_impl == "official":
            augment_seeds = [
                int(torch.randint(0, 100000, (), generator=d.dm_generator))
                for _ in range(d.num_classes)
            ]
        d.optimizer.zero_grad(set_to_none=True)
        dm_total = 0.0
        np_raw_total = 0.0
        np_balanced_total = 0.0
        did_backward = False
        normalizer = d._loss_normalizer()
        for class_idx, view in enumerate(sampled_views):
            if not d._owns_class(class_idx):
                continue
            dm_loss = d._dm_class_loss(
                dm_net, class_idx, real_by_class[class_idx], augment_seeds[class_idx]
            )
            np_loss = d._centroid_class_loss(
                view, class_idx, augment_seed=augment_seeds[class_idx]
            )
            balanced_np_loss = d._balanced_np_loss(np_loss)
            d._backward((dm_loss + d.lambda_np * balanced_np_loss) / normalizer)
            did_backward = True
            dm_total += float(dm_loss.detach())
            np_raw_total += float(np_loss.detach())
            np_balanced_total += float(balanced_np_loss.detach())
        if not did_backward:
            d._backward(d.S.sum() * 0.0)
        dm_total, np_raw_total, np_balanced_total = d._sync_distributed_step(
            dm_total, np_raw_total, np_balanced_total
        )
        d._optimizer_step()
        d._update_np_ema(dm_total, np_raw_total)
        history.append(
            {
                "iter": iteration,
                "loss": (dm_total + d.lambda_np * np_balanced_total) / normalizer,
                "l_dm": dm_total / normalizer,
                "l_np": np_balanced_total / normalizer,
                "l_np_raw": np_raw_total / normalizer,
            }
        )
    return history


def _max_rel_diff(reference: torch.Tensor, new: torch.Tensor) -> float:
    scale = reference.abs().clamp_min(1e-12)
    return float(((reference - new).abs() / scale).max())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 GPU")
def test_capm_vectorized_matches_per_class_loop(tmp_path):
    _write_pool_checkpoints(tmp_path)
    dataset = _dataset()
    pool = _pool(tmp_path)
    targets = precompute_targets(
        pool=pool,
        dataset=dataset,
        num_classes=NUM_CLASSES,
        ipc=IPC,
        batch_size=128,
        kmeans_iterations=2,
        seed=0,
        cache_path=str(tmp_path / "prototypes.pt"),
        dataset_name="Toy",
    )

    cfg = _cfg()
    reference = CAPMDistiller(
        copy.deepcopy(cfg), pool, targets, dataset,
        channel=3, num_classes=NUM_CLASSES, im_size=(32, 32), device=DEVICE,
    )
    vectorized = CAPMDistiller(
        copy.deepcopy(cfg), pool, targets, dataset,
        channel=3, num_classes=NUM_CLASSES, im_size=(32, 32), device=DEVICE,
    )
    # 同 seed 初始化必须位级一致，否则随机流已发散。
    assert torch.equal(reference.S_init, vectorized.S_init)

    ref_history = _run_reference(reference)
    _, new_history = vectorized.run(str(tmp_path / "vectorized_run"))

    keys = ("loss", "l_dm", "l_np", "l_np_raw")
    first_step_rel = max(
        _max_rel_diff(
            torch.tensor([record[key] for record in ref_history[:1]]),
            torch.tensor([record[key] for record in new_history[:1]]),
        )
        for key in keys
    )
    trajectory_rel = {}
    for key in keys:
        ref_series = torch.tensor([record[key] for record in ref_history])
        new_series = torch.tensor([record[key] for record in new_history])
        trajectory_rel[key] = _max_rel_diff(ref_series, new_series)
        torch.testing.assert_close(new_series, ref_series, rtol=TRAJ_RTOL, atol=TRAJ_ATOL)
    syn_normalized = float(
        (reference.S.detach().cpu() - vectorized.S.detach().cpu()).abs().max()
        / reference.S.detach().cpu().abs().max()
    )
    assert syn_normalized <= SYN_NORMALIZED_TOL
    print(
        f"\n[capm vectorized] first-step max rel diff={first_step_rel:.3e} "
        f"(tol rtol={ITER1_RTOL})"
    )
    for key, value in trajectory_rel.items():
        print(f"[capm vectorized] trajectory {key} max rel diff={value:.3e}")
    print(f"[capm vectorized] final S normalized diff={syn_normalized:.3e}")
    assert first_step_rel <= ITER1_RTOL


def _dm_cfg(diffaug_impl: str) -> dict:
    return {
        "seed": SEED,
        "ipc": IPC,
        "model": "ConvNet3IN",
        "dsa": True,
        "diffaug_impl": diffaug_impl,
        "loss_reduction": "sum",
        "dataset_info": {
            "channel": 3,
            "im_size": (32, 32),
            "num_classes": NUM_CLASSES,
        },
        "distill": {
            "iterations": 1,
            "image_lr": 0.1,
            "log_interval": 1,
            "batch_real_per_class": BATCH_REAL,
        },
    }


def _distribution_loss_reference(
    d: DM,
    net: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    real_by_class,
) -> torch.Tensor:
    """向量化前 _distribution_loss 的逐类前向版本。"""
    total = images.new_zeros(())
    for class_idx in range(d.num_classes):
        real = real_by_class[class_idx].to(d.device)
        synthetic = images[labels == class_idx]
        real, synthetic = d._augment_pair(real, synthetic)
        real_features = EmbedderPool.forward_embed(net, real).detach()
        synthetic_features = EmbedderPool.forward_embed(net, synthetic)
        total = total + d.feature_loss(real_features, synthetic_features)
    return total / d.num_classes if d.loss_reduction == "mean" else total


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 GPU")
@pytest.mark.parametrize("diffaug_impl", ["official", "local"])
def test_dm_vectorized_loss_matches_per_class_loop(tmp_path, diffaug_impl):
    dataset = _dataset()
    torch.manual_seed(11)
    net = get_net("ConvNet3IN", channel=3, num_classes=NUM_CLASSES, im_size=(32, 32))
    net = net.to(DEVICE).eval()
    net.requires_grad_(False)

    reference = DM(_dm_cfg(diffaug_impl), dataset, None, DEVICE)
    vectorized = DM(_dm_cfg(diffaug_impl), dataset, None, DEVICE)

    ref_images, ref_labels = init_syn_from_real(
        dataset, NUM_CLASSES, IPC, 3, (32, 32),
        generator=reference.generator, init="real",
    )
    new_images, new_labels = init_syn_from_real(
        dataset, NUM_CLASSES, IPC, 3, (32, 32),
        generator=vectorized.generator, init="real",
    )
    assert torch.equal(ref_images, new_images)
    ref_images = nn.Parameter(ref_images.to(DEVICE))
    new_images = nn.Parameter(new_images.to(DEVICE))
    ref_labels = ref_labels.to(DEVICE)
    new_labels = new_labels.to(DEVICE)

    ref_real = real_batch_per_class(
        dataset, NUM_CLASSES, BATCH_REAL, generator=reference.generator, device=DEVICE
    )
    new_real = real_batch_per_class(
        dataset, NUM_CLASSES, BATCH_REAL, generator=vectorized.generator, device=DEVICE
    )

    ref_loss = _distribution_loss_reference(reference, net, ref_images, ref_labels, ref_real)
    ref_loss.backward()
    new_loss = vectorized._distribution_loss(net, new_images, new_labels, new_real)
    new_loss.backward()

    loss_rel = _max_rel_diff(ref_loss.detach(), new_loss.detach())
    # 逐元素 rel diff 在零点附近无意义；用 max|diff|/max|grad| 的归一化口径。
    grad_normalized = float(
        (ref_images.grad - new_images.grad).abs().max() / ref_images.grad.abs().max()
    )
    print(
        f"\n[dm vectorized impl={diffaug_impl}] loss rel diff={loss_rel:.3e} "
        f"grad normalized diff={grad_normalized:.3e}"
    )
    torch.testing.assert_close(
        new_loss.detach(), ref_loss.detach(), rtol=DM_STEP_RTOL, atol=DM_STEP_ATOL
    )
    assert grad_normalized <= DM_GRAD_NORMALIZED_TOL
