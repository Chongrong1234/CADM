"""CAPM end-to-end smoke test with explicit checkpoint files."""

import torch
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
    checkpoint_root = tmp_path / "embedders" / "Tiny"
    checkpoint_root.mkdir(parents=True)
    torch.manual_seed(7)
    net = get_net("MLP", channel=3, num_classes=2, im_size=(32, 32))
    for epoch in (1, 2):
        torch.save({"state_dict": net.state_dict()}, checkpoint_root / f"MLP_epoch{epoch}.pt")
    return EmbedderPool(
        ["MLP"],
        [1, 2],
        str(tmp_path / "embedders"),
        "Tiny",
        channel=3,
        num_classes=2,
        im_size=(32, 32),
        device="cpu",
    )


def test_capm_smoke(tmp_path):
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
        cache_path=str(tmp_path / "prototypes.pt"),
        dataset_name="Tiny",
    )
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
    cfg = {
        "seed": 0,
        "ipc": 2,
        "lambda_np": 1.0,
        "initialization": {
            "target_arch": "MLP",
            "target_checkpoint_epoch": 1,
        },
        "distill": {
            "iterations": 2,
            "image_lr": 0.1,
            "log_interval": 1,
            "save_interval": 2,
        },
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
