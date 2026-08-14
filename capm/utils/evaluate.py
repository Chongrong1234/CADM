"""Single-process training and evaluation for checkpoint creation and synthetic data."""

import json
import os
from typing import Dict, Mapping, Optional, Sequence

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model.nets import get_net


def _accuracy(logits: torch.Tensor, labels: torch.Tensor) -> int:
    return int(logits.argmax(dim=1).eq(labels).sum())


def _train_epoch(
    net: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: str,
    epoch: int,
    print_freq: int,
) -> Dict[str, float]:
    net.train()
    loss_sum = 0.0
    correct_sum = 0
    sample_sum = 0
    for step, (images, labels) in enumerate(loader):
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = net(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        scheduler.step()

        batch_size = labels.shape[0]
        loss_sum += float(loss.detach()) * batch_size
        correct_sum += _accuracy(logits.detach(), labels)
        sample_sum += batch_size
        if step % print_freq == 0:
            print(
                f"[train] epoch={epoch} step={step}/{len(loader)} "
                f"loss={loss.detach().item():.4f} "
                f"top1={100.0 * correct_sum / sample_sum:.2f}"
            )
    return {"loss": loss_sum / sample_sum, "top1": 100.0 * correct_sum / sample_sum}


@torch.no_grad()
def _test_epoch(
    net: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
    epoch: int,
    print_freq: int,
) -> Dict[str, float]:
    net.eval()
    loss_sum = 0.0
    correct_sum = 0
    sample_sum = 0
    for step, (images, labels) in enumerate(loader):
        images = images.to(device)
        labels = labels.to(device)
        logits = net(images)
        loss = criterion(logits, labels)
        batch_size = labels.shape[0]
        loss_sum += float(loss) * batch_size
        correct_sum += _accuracy(logits, labels)
        sample_sum += batch_size
        if step % print_freq == 0:
            print(
                f"[eval] epoch={epoch} step={step}/{len(loader)} "
                f"top1={100.0 * correct_sum / sample_sum:.2f}"
            )
    return {"loss": loss_sum / sample_sum, "top1": 100.0 * correct_sum / sample_sum}


def train_net(
    net: nn.Module,
    train_set,
    test_set,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    momentum: float,
    weight_decay: float,
    nesterov: bool,
    min_lr: float,
    device: str,
    print_freq: int = 50,
    num_workers: int = 2,
    snapshot_epochs: Optional[Mapping[int, int]] = None,
    snapshot_dir: Optional[str] = None,
    snapshot_meta: Optional[dict] = None,
) -> float:
    """Train one network and write each requested epoch checkpoint."""

    loader_tr = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    loader_te = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    net.to(device)
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.SGD(
        net.parameters(),
        lr,
        momentum=momentum,
        weight_decay=weight_decay,
        nesterov=nesterov,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=len(loader_tr) * epochs,
        eta_min=min_lr,
    )
    if snapshot_epochs and snapshot_dir is not None:
        os.makedirs(snapshot_dir, exist_ok=True)

    accuracy = 0.0
    for epoch in range(1, epochs + 1):
        train_stats = _train_epoch(
            net,
            loader_tr,
            criterion,
            optimizer,
            scheduler,
            device,
            epoch,
            print_freq,
        )
        test_stats = _test_epoch(net, loader_te, criterion, device, epoch, print_freq)
        accuracy = test_stats["top1"]
        print(
            f"[epoch {epoch}/{epochs}] train_loss={train_stats['loss']:.4f} "
            f"train_top1={train_stats['top1']:.2f} test_top1={accuracy:.2f}"
        )
        if snapshot_epochs and epoch in snapshot_epochs:
            filename = f"{snapshot_meta['arch']}_epoch{epoch}.pt"
            torch.save(
                {
                    **snapshot_meta,
                    "epoch": epoch,
                    "acc": accuracy,
                    "state_dict": net.state_dict(),
                },
                os.path.join(snapshot_dir, filename),
            )
            print(f"[snapshot] epoch {epoch} -> {filename} (acc {accuracy:.2f})")
    return accuracy


def evaluate_syn(
    syn_path: str,
    archs: Sequence[str],
    test_set,
    *,
    channel: int,
    num_classes: int,
    im_size,
    epochs: int,
    batch_size: int,
    lr: float,
    momentum: float,
    weight_decay: float,
    nesterov: bool,
    min_lr: float,
    device: str,
    print_freq: int = 50,
    num_workers: int = 2,
    seed: int = 0,
    json_path: Optional[str] = None,
) -> Dict[str, float]:
    """Train each evaluation architecture on the synthetic artifact."""

    data = torch.load(syn_path, map_location="cpu", weights_only=True)
    images, labels = data["images"], data["labels"]
    print(
        f"[evaluate] synthetic={syn_path}, images={images.shape[0]}, "
        f"iteration={data.get('iteration')}"
    )
    train_set = TensorDataset(images, labels)

    accuracies: Dict[str, float] = {}
    for arch in archs:
        torch.manual_seed(seed)
        net = get_net(arch, channel, num_classes, im_size)
        accuracies[arch] = train_net(
            net,
            train_set,
            test_set,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=nesterov,
            min_lr=min_lr,
            device=device,
            print_freq=print_freq,
            num_workers=num_workers,
        )
        print(f"[evaluate] {arch}: test top1 = {accuracies[arch]:.2f}")

    print("[evaluate] summary=" + json.dumps(accuracies, indent=1))
    if json_path:
        os.makedirs(os.path.dirname(os.path.abspath(json_path)), exist_ok=True)
        with open(json_path, "w", encoding="utf-8") as file:
            json.dump({"syn": syn_path, "accs": accuracies}, file, ensure_ascii=False, indent=1)
    return accuracies
