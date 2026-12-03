"""CAPM end-to-end smoke test with explicit checkpoint files."""

import json
import socket
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import TensorDataset

from method.capm import CAPMDistiller
from model.embedder_pool import EmbedderPool
from model.nets import get_net
from utils.capm_targets import precompute_targets


def _dataset() -> TensorDataset:
    torch.manual_seed(4)
    images = torch.randn(16, 3, 32, 32)
    labels = torch.tensor([0] * 8 + [1] * 8)
    dataset = TensorDataset(images, labels)
    dataset.targets = labels
    return dataset


def _pool(tmp_path) -> EmbedderPool:
    _write_pool_checkpoints(tmp_path)
    return _load_pool(tmp_path)


def _write_pool_checkpoints(root) -> None:
    root = Path(root)
    checkpoint_root = root / "embedders" / "Tiny"
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(7)
    net = get_net("MLP", channel=3, num_classes=2, im_size=(32, 32))
    for epoch in (1, 2):
        torch.save({"state_dict": net.state_dict()}, checkpoint_root / f"MLP_epoch{epoch}.pt")


def _load_pool(root) -> EmbedderPool:
    root = Path(root)
    return EmbedderPool(
        ["MLP"],
        [1, 2],
        str(root / "embedders"),
        "Tiny",
        channel=3,
        num_classes=2,
        im_size=(32, 32),
        device="cpu",
    )


def _targets(root, dataset, pool):
    root = Path(root)
    return precompute_targets(
        pool,
        dataset,
        num_classes=2,
        ipc=2,
        batch_size=4,
        kmeans_iterations=3,
        seed=0,
        cache_path=str(root / "prototypes.pt"),
        dataset_name="Tiny",
    )


def _cfg(iterations: int = 2) -> dict:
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


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _ddp_worker(rank: int, world_size: int, root: str, init_method: str) -> None:
    dist.init_process_group(
        backend="gloo",
        rank=rank,
        world_size=world_size,
        init_method=init_method,
    )
    try:
        dataset = _dataset()
        pool = _load_pool(root)
        targets = _targets(root, dataset, pool)
        distiller = CAPMDistiller(
            _cfg(iterations=3),
            pool,
            targets,
            dataset,
            channel=3,
            num_classes=2,
            im_size=(32, 32),
            device="cpu",
            distributed=True,
            rank=rank,
            world_size=world_size,
        )
        distiller.run(str(Path(root) / "ddp_run"))
    finally:
        dist.destroy_process_group()


def test_capm_smoke(tmp_path):
    dataset = _dataset()
    pool = _pool(tmp_path)
    targets = _targets(tmp_path, dataset, pool)
    cached_targets = precompute_targets(
        pool,
        dataset,
        num_classes=2,
        ipc=2,
        batch_size=4,
        kmeans_iterations=3,
        seed=0,
        cache_path=str(tmp_path / "prototypes.pt"),
        dataset_name="Tiny",
    )
    assert cached_targets["key"] == targets["key"]
    for view_target in cached_targets["views"].values():
        weights = view_target["prototype_weights"]
        assert weights.shape == (2, 2)
        torch.testing.assert_close(
            weights.sum(dim=1),
            torch.ones(2),
        )
        assert torch.all(weights > 0)
    cfg = _cfg()
    distiller = CAPMDistiller(
        cfg,
        pool,
        targets,
        dataset,
        channel=3,
        num_classes=2,
        im_size=(32, 32),
        device="cpu",
    )
    medoids = targets["views"][(0, 0)]["medoid_indices"]
    for class_idx in range(2):
        for prototype_idx in range(2):
            image_idx = class_idx * 2 + prototype_idx
            assert torch.equal(
                distiller.S_init[image_idx],
                dataset[int(medoids[class_idx, prototype_idx])][0],
            )

    final_path, history = distiller.run(str(tmp_path / "run"))
    assert len(history) == 2
    assert all(torch.isfinite(torch.tensor(item["loss"])) for item in history)
    assert distiller.S.grad is not None
    assert distiller.S.grad.abs().sum() > 0
    assert not torch.equal(distiller.S.detach().cpu(), distiller.S_init)

    artifact = torch.load(final_path, map_location="cpu", weights_only=True)
    assert artifact["images"].shape == (4, 3, 32, 32)
    assert artifact["labels"].tolist() == [0, 0, 1, 1]


def test_capm_accepts_external_initialization_medoids(tmp_path):
    dataset = _dataset()
    pool = _pool(tmp_path)
    targets = _targets(tmp_path, dataset, pool)
    cfg = _cfg()
    external_medoids = torch.tensor([[1, 0], [9, 8]], dtype=torch.long)
    distiller = CAPMDistiller(
        cfg,
        pool,
        targets,
        dataset,
        channel=3,
        num_classes=2,
        im_size=(32, 32),
        device="cpu",
        initialization_medoid_indices=external_medoids,
    )

    for class_idx in range(2):
        for prototype_idx in range(2):
            image_idx = class_idx * 2 + prototype_idx
            dataset_idx = int(external_medoids[class_idx, prototype_idx])
            assert torch.equal(distiller.S_init[image_idx], dataset[dataset_idx][0])


def test_capm_cluster_init_samples_centers_with_replacement(tmp_path):
    """IPC > #centers: cluster init fills IPC slots by sampling centers with replacement."""
    dataset = _dataset()
    pool = _pool(tmp_path)
    targets = _targets(tmp_path, dataset, pool)  # kmeans, K=2 centers per class
    cfg = _cfg()
    cfg["init"] = "cluster"
    cfg["ipc"] = 4  # IPC=4 > K=2
    distiller = CAPMDistiller(
        cfg,
        pool,
        targets,
        dataset,
        channel=3,
        num_classes=2,
        im_size=(32, 32),
        device="cpu",
    )
    medoids = targets["views"][(0, 0)]["medoid_indices"]
    for class_idx in range(2):
        center_images = [dataset[int(i)][0] for i in medoids[class_idx]]
        for j in range(4):
            image = distiller.S_init[class_idx * 4 + j]
            assert any(torch.equal(image, center) for center in center_images)

    again = CAPMDistiller(
        cfg,
        pool,
        targets,
        dataset,
        channel=3,
        num_classes=2,
        im_size=(32, 32),
        device="cpu",
    )
    assert torch.equal(again.S_init, distiller.S_init)


def test_capm_cluster_init_supports_variable_length_medoids(tmp_path):
    """hdbscan_natural-style variable cluster counts work with cluster init."""
    dataset = _dataset()
    pool = _pool(tmp_path)
    targets = _targets(tmp_path, dataset, pool)
    cfg = _cfg()
    cfg["init"] = "cluster"
    cfg["ipc"] = 3
    external_medoids = [torch.tensor([0, 3]), torch.tensor([9])]
    distiller = CAPMDistiller(
        cfg,
        pool,
        targets,
        dataset,
        channel=3,
        num_classes=2,
        im_size=(32, 32),
        device="cpu",
        initialization_medoid_indices=external_medoids,
    )
    class0_centers = [dataset[0][0], dataset[3][0]]
    for j in range(3):
        assert any(torch.equal(distiller.S_init[j], c) for c in class0_centers)
        assert torch.equal(distiller.S_init[3 + j], dataset[9][0])

    cfg["init"] = "medoid"
    with pytest.raises(ValueError, match="fixed number of prototypes"):
        CAPMDistiller(
            cfg,
            pool,
            targets,
            dataset,
            channel=3,
            num_classes=2,
            im_size=(32, 32),
            device="cpu",
            initialization_medoid_indices=external_medoids,
        )


def test_capm_clamps_images_after_optimizer_step(tmp_path):
    dataset = _dataset()
    pool = _pool(tmp_path)
    targets = _targets(tmp_path, dataset, pool)
    distiller = CAPMDistiller(
        _cfg(),
        pool,
        targets,
        dataset,
        channel=3,
        num_classes=2,
        im_size=(32, 32),
        device="cpu",
        image_mean=(0.5, 0.5, 0.5),
        image_std=(0.5, 0.5, 0.5),
    )
    with torch.no_grad():
        distiller.S.fill_(5.0)
    distiller.S.grad = torch.zeros_like(distiller.S)
    distiller._optimizer_step()
    assert float(distiller.S.max()) <= 1.0
    assert float(distiller.S.min()) >= -1.0


def test_capm_records_balanced_np_loss(tmp_path):
    dataset = _dataset()
    pool = _pool(tmp_path)
    targets = _targets(tmp_path, dataset, pool)
    cfg = _cfg(iterations=2)
    cfg["np_balance"] = {
        "enabled": True,
        "mode": "ema_tanh",
        "ema_decay": 0.99,
        "cap_multiplier": 3.0,
        "eps": 1e-8,
    }
    distiller = CAPMDistiller(
        cfg,
        pool,
        targets,
        dataset,
        channel=3,
        num_classes=2,
        im_size=(32, 32),
        device="cpu",
    )
    _, history = distiller.run(str(tmp_path / "balanced_run"))
    assert all("l_np_raw" in record for record in history)
    assert all("np_balance_dm_ema" in record for record in history)
    assert all(torch.isfinite(torch.tensor(record["loss"])) for record in history)


def test_capm_soft_ot_matching_smoke(tmp_path):
    dataset = _dataset()
    pool = _pool(tmp_path)
    targets = _targets(tmp_path, dataset, pool)
    cfg = _cfg(iterations=2)
    cfg.update(
        {
            "prototype_matching": "soft_ot",
            "prototype_ot_epsilon": 0.5,
            "prototype_ot_iterations": 20,
        }
    )
    distiller = CAPMDistiller(
        cfg,
        pool,
        targets,
        dataset,
        channel=3,
        num_classes=2,
        im_size=(32, 32),
        device="cpu",
    )
    _, history = distiller.run(str(tmp_path / "soft_ot_run"))
    assert len(history) == 2
    assert all(torch.isfinite(torch.tensor(item["loss"])) for item in history)


def test_capm_factor2_decodes_effective_ipc_fourfold(tmp_path):
    """IDC-style 2x2 decoding expands base IPC while matching 4x prototypes."""
    dataset = _dataset()
    pool = _pool(tmp_path)
    targets = precompute_targets(
        pool,
        dataset,
        num_classes=2,
        ipc=2,
        batch_size=4,
        kmeans_iterations=3,
        seed=0,
        cache_path=str(tmp_path / "factor2_prototypes.pt"),
        dataset_name="Tiny",
    )
    cfg = _cfg(iterations=2)
    cfg.update({"factor": 2, "init": "mix"})
    distiller = CAPMDistiller(
        cfg,
        pool,
        targets,
        dataset,
        channel=3,
        num_classes=2,
        im_size=(32, 32),
        device="cpu",
    )
    assert distiller.effective_ipc == 8
    assert distiller._decoded_class_images(0).shape[0] == 8
    final_path, history = distiller.run(str(tmp_path / "factor2_run"))
    assert len(history) == 2
    artifact = torch.load(final_path, map_location="cpu", weights_only=True)
    assert artifact["images"].shape == (16, 3, 32, 32)
    assert artifact["labels"].tolist() == [0] * 8 + [1] * 8
    assert artifact["base_ipc"] == 2
    assert artifact["factor"] == 2


def test_capm_random_matching_smoke(tmp_path):
    dataset = _dataset()
    pool = _pool(tmp_path)
    targets = _targets(tmp_path, dataset, pool)
    cfg = _cfg(iterations=2)
    cfg["prototype_matching"] = "random"
    distiller = CAPMDistiller(
        cfg,
        pool,
        targets,
        dataset,
        channel=3,
        num_classes=2,
        im_size=(32, 32),
        device="cpu",
    )
    _, history = distiller.run(str(tmp_path / "random_run"))
    assert len(history) == 2
    assert all(torch.isfinite(torch.tensor(item["loss"])) for item in history)


@pytest.mark.skipif(not dist.is_available(), reason="torch.distributed unavailable")
def test_capm_ddp_matches_single_process(tmp_path):
    _write_pool_checkpoints(tmp_path)
    dataset = _dataset()
    pool = _load_pool(tmp_path)
    targets = _targets(tmp_path, dataset, pool)
    single = CAPMDistiller(
        _cfg(iterations=3),
        pool,
        targets,
        dataset,
        channel=3,
        num_classes=2,
        im_size=(32, 32),
        device="cpu",
    )
    _, single_history = single.run(str(tmp_path / "single_run"))

    world_size = 2
    init_method = f"tcp://127.0.0.1:{_free_port()}"
    mp.spawn(
        _ddp_worker,
        args=(world_size, str(tmp_path), init_method),
        nprocs=world_size,
        join=True,
    )

    with open(tmp_path / "ddp_run" / "history.json", encoding="utf-8") as file:
        ddp_history = json.load(file)
    ddp_artifact = torch.load(
        tmp_path / "ddp_run" / "syn_final.pt",
        map_location="cpu",
        weights_only=True,
    )

    single_losses = torch.tensor([item["loss"] for item in single_history])
    ddp_losses = torch.tensor([item["loss"] for item in ddp_history])
    torch.testing.assert_close(ddp_losses, single_losses, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(
        ddp_artifact["images"],
        single.S.detach().cpu(),
        rtol=1e-6,
        atol=1e-6,
    )
