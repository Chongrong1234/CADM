"""Single-process training and evaluation for checkpoint creation and synthetic data."""

import json
import os
import statistics
from typing import Callable, Dict, Mapping, Optional, Sequence

import torch
import torch.distributed as dist
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model.nets import get_net
from utils.diffaugment import DiffAugmentParams, diff_augment_official
from utils.distributed import DistContext
from utils.profiling import nvtx_range


def _train_epoch(
    net: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: str,
    epoch: int,
    print_freq: int,
    augment_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    scheduler_step_per_batch: bool = True,
    amp: bool = False,
) -> Dict[str, float]:
    net.train()
    # bf16 autocast 为 opt-in（--amp）：卷积/矩阵乘走 bf16 tensor core，
    # cross_entropy 等归约仍按 autocast 规则在 fp32 计算；CPU 上自动禁用。
    amp_enabled = amp and torch.device(device).type == "cuda"
    # 在 device 侧累计（loss 用 float64、正确数用 int64，逐 batch 顺序与旧 CPU
    # 累计相同，数值逐位一致），把每步两次 GPU→CPU 同步降为仅打印/收尾时同步。
    loss_sum = torch.zeros((), dtype=torch.float64, device=device)
    correct_sum = torch.zeros((), dtype=torch.int64, device=device)
    sample_sum = 0
    for step, (images, labels) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if augment_fn is not None:
            with nvtx_range("train.augment"):
                images = augment_fn(images)
        optimizer.zero_grad(set_to_none=True)
        with nvtx_range("train.forward"):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                logits = net(images)
                loss = criterion(logits, labels)
        with nvtx_range("train.backward"):
            loss.backward()
        with nvtx_range("train.optimizer_step"):
            optimizer.step()
        if scheduler is not None and scheduler_step_per_batch:
            scheduler.step()

        batch_size = labels.shape[0]
        loss_sum += loss.detach().to(torch.float64) * batch_size
        correct_sum += logits.detach().argmax(dim=1).eq(labels).sum()
        sample_sum += batch_size
        if print_freq > 0 and step % print_freq == 0:
            print(
                f"[train] epoch={epoch} step={step}/{len(loader)} "
                f"loss={loss.detach().item():.4f} "
                f"top1={100.0 * float(correct_sum) / sample_sum:.2f}"
            )
    return {
        "loss": float(loss_sum) / sample_sum,
        "top1": 100.0 * float(correct_sum) / sample_sum,
    }


@torch.no_grad()
def _test_epoch(
    net: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
    epoch: int,
    print_freq: int,
    amp: bool = False,
) -> Dict[str, float]:
    net.eval()
    amp_enabled = amp and torch.device(device).type == "cuda"
    loss_sum = torch.zeros((), dtype=torch.float64, device=device)
    correct_sum = torch.zeros((), dtype=torch.int64, device=device)
    sample_sum = 0
    for step, (images, labels) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with nvtx_range("eval.forward"):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                logits = net(images)
                loss = criterion(logits, labels)
        batch_size = labels.shape[0]
        loss_sum += loss.to(torch.float64) * batch_size
        correct_sum += logits.argmax(dim=1).eq(labels).sum()
        sample_sum += batch_size
        if print_freq > 0 and step % print_freq == 0:
            print(
                f"[eval] epoch={epoch} step={step}/{len(loader)} "
                f"top1={100.0 * float(correct_sum) / sample_sum:.2f}"
            )
    return {
        "loss": float(loss_sum) / sample_sum,
        "top1": 100.0 * float(correct_sum) / sample_sum,
    }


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
    augment_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    scheduler_type: str = "cosine",
    snapshot_epochs: Optional[Mapping[int, int]] = None,
    snapshot_dir: Optional[str] = None,
    snapshot_meta: Optional[dict] = None,
    test_interval: int = 1,
    optimizer_type: str = "sgd",
    adamw_lr: Optional[float] = None,
    select_best: bool = False,
    amp: bool = False,
    history: Optional[list[dict]] = None,
) -> float:
    """Train one network and optionally append per-epoch curve records.

    ``history`` is caller-owned.  Each epoch receives train loss/accuracy and
    the current learning rate; epochs selected by ``test_interval`` also
    receive test loss/accuracy.  Supplying no list preserves the historical
    return value and runtime behavior.
    """

    pin_memory = torch.device(device).type == "cuda"
    # 合成集是内存 TensorDataset，worker 进程只有 IPC 开销；真实数据集保持
    # 配置的 workers 做并行解码。两者每个 epoch 消耗的全局 RNG 次数相同
    # （_BaseDataLoaderIter 恒抽一次 base_seed），shuffle 顺序不受影响。
    train_workers = 0 if isinstance(train_set, TensorDataset) else num_workers
    loader_tr = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=train_workers,
        pin_memory=pin_memory,
    )
    loader_te = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    net.to(device)
    criterion = nn.CrossEntropyLoss().to(device)
    if str(optimizer_type).lower() == "adamw":
        optimizer = torch.optim.AdamW(
            net.parameters(),
            lr=float(adamw_lr if adamw_lr is not None else lr),
            weight_decay=weight_decay,
        )
    elif str(optimizer_type).lower() == "sgd":
        optimizer = torch.optim.SGD(
            net.parameters(),
            lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=nesterov,
        )
    else:
        raise ValueError(f"Unknown optimizer_type: {optimizer_type}")
    scheduler_type = scheduler_type.lower()
    if scheduler_type == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=len(loader_tr) * epochs,
            eta_min=min_lr,
        )
        scheduler_step_per_batch = True
    elif scheduler_type in {"step_half", "dm_official"}:
        scheduler = None
        scheduler_step_per_batch = False
    elif scheduler_type == "step_milestones":
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=[2 * epochs // 3, 5 * epochs // 6],
            gamma=0.2,
        )
        scheduler_step_per_batch = False
    elif scheduler_type == "step_quarters":
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=[epochs // 5, 2 * epochs // 5, 3 * epochs // 5, 4 * epochs // 5],
            gamma=0.5,
        )
        scheduler_step_per_batch = False
    else:
        raise ValueError(f"Unknown scheduler_type: {scheduler_type}")
    if snapshot_epochs and snapshot_dir is not None:
        os.makedirs(snapshot_dir, exist_ok=True)

    accuracy = 0.0
    best_accuracy = 0.0
    # The released DM evaluator runs ``range(Epoch + 1)``.  Keep the existing
    # project-wide epoch convention for other methods and opt into the exact DM
    # convention only through ``scheduler_type='dm_official'``.
    epoch_sequence = (
        range(0, epochs + 1)
        if scheduler_type == "dm_official"
        else range(1, epochs + 1)
    )
    final_epoch = epochs
    for epoch in epoch_sequence:
        should_test = (
            epoch == final_epoch
            or (
                test_interval > 0
                and epoch % test_interval == 0
                and not (scheduler_type == "dm_official" and epoch == 0)
            )
            or bool(snapshot_epochs and epoch in snapshot_epochs)
        )
        log_epoch = (
            epoch == epoch_sequence.start
            or epoch == final_epoch
            or (print_freq > 0 and epoch % print_freq == 0)
            or should_test
        )
        epoch_print_freq = print_freq if log_epoch else 0
        with nvtx_range("train.epoch"):
            train_stats = _train_epoch(
                net,
                loader_tr,
                criterion,
                optimizer,
                scheduler,
                device,
                epoch,
                epoch_print_freq,
                augment_fn=augment_fn,
                scheduler_step_per_batch=scheduler_step_per_batch,
                amp=amp,
            )
        if scheduler_type == "dm_official" and epoch == epochs // 2 + 1:
            # Official evaluate_synset reconstructs SGD here, intentionally
            # clearing momentum buffers rather than only changing group LR.
            optimizer = torch.optim.SGD(
                net.parameters(),
                lr * 0.1,
                momentum=momentum,
                weight_decay=weight_decay,
                nesterov=nesterov,
            )
        elif scheduler_type == "step_half" and epoch == epochs // 2 + 1:
            for group in optimizer.param_groups:
                group["lr"] *= 0.1
        elif scheduler_type == "step_milestones" and scheduler is not None:
            scheduler.step()
        test_stats = None
        if should_test:
            test_stats = _test_epoch(net, loader_te, criterion, device, epoch, epoch_print_freq, amp=amp)
            accuracy = test_stats["top1"]
            best_accuracy = max(best_accuracy, accuracy)
        if history is not None:
            row = {
                "epoch": int(epoch),
                "train_loss": float(train_stats["loss"]),
                "train_top1": float(train_stats["top1"]),
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
            if test_stats is not None:
                row.update(
                    {
                        "test_loss": float(test_stats["loss"]),
                        "test_top1": float(test_stats["top1"]),
                    }
                )
            history.append(row)
        if log_epoch:
            test_text = f"{accuracy:.2f}" if should_test else "NA"
            print(
                f"[epoch {epoch}/{epochs}] train_loss={train_stats['loss']:.4f} "
                f"train_top1={train_stats['top1']:.2f} test_top1={test_text}"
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
    return best_accuracy if select_best else accuracy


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
    repeats: int = 1,
    augment_train: bool = False,
    dsa_strategy: str = "color_crop_cutout_flip_scale_rotate",
    dsa: bool = False,
    diffaug_impl: str = "local",
    scheduler_type: str = "cosine",
    optimizer_type: str = "sgd",
    adamw_lr: Optional[float] = None,
    select_best: bool = False,
    test_interval: Optional[int] = None,
    amp: bool = False,
    dist_ctx: Optional[DistContext] = None,
) -> Dict[str, float]:
    """Train each evaluation architecture on the synthetic artifact.

    dist_ctx（DDP）下把 (arch, repeat) 任务按 rank 交错分片：每个任务的 seed
    与单进程一致，all-gather 汇总后的结果与单进程逐位相同；JSON 仅 rank0 写。
    """

    data = torch.load(syn_path, map_location="cpu", weights_only=True)
    images, labels = data["images"], data["labels"]
    ctx = dist_ctx if (dist_ctx is not None and dist_ctx.enabled) else None
    rank = ctx.rank if ctx is not None else 0
    world_size = ctx.world_size if ctx is not None else 1
    if ctx is None or ctx.is_main:
        print(
            f"[evaluate] synthetic={syn_path}, images={images.shape[0]}, "
            f"iteration={data.get('iteration')}"
        )
    train_set = TensorDataset(images, labels)
    if augment_train:
        if not dsa:
            raise ValueError("augment_train currently requires dsa=True")
        if diffaug_impl != "official":
            raise ValueError("augment_train currently supports diffaug_impl='official'")
        aug_params = DiffAugmentParams()

        def augment_fn(batch: torch.Tensor) -> torch.Tensor:
            return diff_augment_official(batch, dsa_strategy, params=aug_params)
    else:
        augment_fn = None

    # DDP：把 (arch, repeat) 任务按 rank 交错分片；每任务 seed 与单进程一致，
    # all-gather 汇总后与单进程结果逐位相同。
    tasks = [(arch, repeat_idx) for arch in archs for repeat_idx in range(int(repeats))]
    local_accs: Dict[str, Dict[int, float]] = {}
    local_curves: Dict[str, Dict[int, list[dict]]] = {}
    for arch, repeat_idx in tasks[rank::world_size]:
        run_seed = int(seed) + repeat_idx
        print(f"[evaluate] arch={arch} repeat={repeat_idx + 1}/{repeats} "
              f"seed={run_seed} rank={rank}")
        torch.manual_seed(run_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(run_seed)
        net = get_net(arch, channel, num_classes, im_size)
        curve: list[dict] = []
        with nvtx_range(f"evaluate.train.{arch}"):
            acc = train_net(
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
                augment_fn=augment_fn,
                scheduler_type=scheduler_type,
                test_interval=int(test_interval or epochs),
                optimizer_type=optimizer_type,
                adamw_lr=adamw_lr,
                select_best=select_best,
                amp=amp,
                history=curve,
            )
        local_accs.setdefault(arch, {})[repeat_idx] = acc
        local_curves.setdefault(arch, {})[repeat_idx] = curve

    if ctx is not None:
        gathered: list = [None] * world_size
        dist.all_gather_object(
            gathered,
            {"accs": local_accs, "curves": local_curves},
        )
    else:
        gathered = [{"accs": local_accs, "curves": local_curves}]

    accuracies: Dict[str, float] = {}
    repeat_details: Dict[str, list[float]] = {}
    curve_details: Dict[str, list[list[dict]]] = {}
    for arch in archs:
        per_repeat: Dict[int, float] = {}
        per_repeat_curves: Dict[int, list[dict]] = {}
        for part in gathered:
            per_repeat.update(part["accs"].get(arch, {}))
            per_repeat_curves.update(part["curves"].get(arch, {}))
        repeat_accs = [per_repeat[i] for i in sorted(per_repeat)]
        repeat_curves = [per_repeat_curves[i] for i in sorted(per_repeat_curves)]
        repeat_details[arch] = repeat_accs
        curve_details[arch] = repeat_curves
        accuracies[arch] = statistics.fmean(repeat_accs)
        if ctx is None or ctx.is_main:
            std = statistics.pstdev(repeat_accs) if len(repeat_accs) > 1 else 0.0
            print(f"[evaluate] {arch}: test top1 = {accuracies[arch]:.2f} +/- {std:.2f}")

    if ctx is None or ctx.is_main:
        print("[evaluate] summary=" + json.dumps(accuracies, indent=1))
        if json_path:
            os.makedirs(os.path.dirname(os.path.abspath(json_path)), exist_ok=True)
            with open(json_path, "w", encoding="utf-8") as file:
                json.dump(
                    {
                        "syn": syn_path,
                        "accs": accuracies,
                        "repeat_accs": repeat_details,
                        "curves": curve_details,
                        "curve_test_interval": int(test_interval or epochs),
                    },
                    file,
                    ensure_ascii=False,
                    indent=1,
                )
    return accuracies
