"""批量图像提取的位级一致性验证。

extract_all_images / class_tensor_cache / full_train_tensor 必须和旧的
逐张 __getitem__ 路径产生完全相同（torch.equal）的张量，并且不消耗全局 RNG，
这样切换实现后同 seed 实验结果保持不变。
"""

from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from dataset import extract_all_images, load_dataset
from dataset.paths import default_data_root
from method.common import class_tensor_cache, full_train_tensor, real_batch_per_class


def _available(name: str) -> bool:
    from dataset.paths import resolve_data_path

    try:
        root = Path(resolve_data_path(name, str(default_data_root())))
    except ValueError:
        return False
    return root.exists()


def _subset_indices(n: int) -> torch.Tensor:
    head = torch.arange(min(256, n))
    stride = max(1, n // 1024)
    body = torch.arange(0, n, stride)
    return torch.unique(torch.cat([head, body]))


@pytest.mark.parametrize("name", ["CIFAR10", "CIFAR100", "SVHN", "MNIST"])
def test_extract_all_images_bitwise(name):
    if not _available(name):
        pytest.skip(f"{name} 数据不可用")
    _, _, _, _, _, _, dst_train, dst_test = load_dataset(name, str(default_data_root()))
    for dataset in (dst_train, dst_test):
        images = extract_all_images(dataset)
        indices = _subset_indices(len(dataset))
        reference = torch.stack([dataset[int(i)][0] for i in indices])
        assert torch.equal(images[indices], reference), f"{name} 批量提取与逐张取图不一致"


def test_extract_all_images_dm_official_normalization():
    if not _available("CIFAR10"):
        pytest.skip("CIFAR10 数据不可用")
    *_, dst_train, _ = load_dataset(
        "CIFAR10", str(default_data_root()), normalization="dm_official"
    )
    images = extract_all_images(dst_train)
    indices = _subset_indices(len(dst_train))
    reference = torch.stack([dst_train[int(i)][0] for i in indices])
    assert torch.equal(images[indices], reference)


def test_extract_all_images_tiny_imagenet_loader_fallback():
    if not _available("TinyImageNet"):
        pytest.skip("TinyImageNet 数据不可用")
    *_, dst_train, dst_test = load_dataset("TinyImageNet", str(default_data_root()))
    for dataset in (dst_train, dst_test):
        images = extract_all_images(dataset, num_workers=4)
        indices = _subset_indices(len(dataset))[:256]
        reference = torch.stack([dataset[int(i)][0] for i in indices])
        assert torch.equal(images[indices], reference)


@pytest.mark.parametrize("name", ["CIFAR10", "SVHN", "MNIST", "TinyImageNet"])
def test_extract_all_images_rng_neutral(name):
    if not _available(name):
        pytest.skip(f"{name} 数据不可用")
    *_, dst_train, _ = load_dataset(name, str(default_data_root()))
    torch.manual_seed(20240801)
    expected = torch.rand(4)
    torch.manual_seed(20240801)
    extract_all_images(dst_train, num_workers=2)
    actual = torch.rand(4)
    assert torch.equal(actual, expected), "extract_all_images 消耗了全局 RNG"


def test_class_and_full_caches_match_per_item():
    if not _available("CIFAR10"):
        pytest.skip("CIFAR10 数据不可用")
    *_, dst_train, _ = load_dataset("CIFAR10", str(default_data_root()))
    full = full_train_tensor(dst_train)
    probe = torch.arange(0, len(dst_train), 997)
    reference = torch.stack([dst_train[int(i)][0] for i in probe])
    assert torch.equal(full[probe], reference)

    class_tensors = class_tensor_cache(dst_train, 10)
    targets = torch.as_tensor(dst_train.targets)
    for c in range(10):
        idx = torch.nonzero(targets == c).flatten()[:32]
        reference = torch.stack([dst_train[int(i)][0] for i in idx])
        assert torch.equal(class_tensors[c][:32], reference)


def test_real_batch_per_class_cache_matches_reference():
    if not _available("CIFAR10"):
        pytest.skip("CIFAR10 数据不可用")
    *_, dst_train, _ = load_dataset("CIFAR10", str(default_data_root()))
    cached = real_batch_per_class(
        dst_train, 10, 64, generator=torch.Generator().manual_seed(7)
    )
    reference = real_batch_per_class(
        dst_train, 10, 64, generator=torch.Generator().manual_seed(7), use_cache=False
    )
    for c in range(10):
        assert torch.equal(cached[c], reference[c]), f"类别 {c} 采样结果与旧路径不一致"


def _tiny_train_run(num_workers: int) -> tuple[float, float]:
    from model.nets import get_net
    from utils.evaluate import train_net

    torch.manual_seed(11)
    images = torch.randn(200, 3, 32, 32)
    labels = torch.arange(200) % 10
    train_set = TensorDataset(images, labels)
    test_set = TensorDataset(images[:80], labels[:80])
    net = get_net("ConvNet3", 3, 10, (32, 32))
    accuracy = train_net(
        net,
        train_set,
        test_set,
        epochs=3,
        batch_size=32,
        lr=0.01,
        momentum=0.9,
        weight_decay=5e-4,
        nesterov=False,
        min_lr=0.0,
        device="cpu",
        print_freq=0,
        num_workers=num_workers,
        test_interval=1,
    )
    weight_sum = float(sum(float(p.abs().sum()) for p in net.parameters()))
    return accuracy, weight_sum


def test_train_net_tensor_dataset_worker_count_parity():
    """TensorDataset 下 num_workers=0 与 >0 的训练轨迹必须逐位一致。

    torch 的 _BaseDataLoaderIter 无论 workers 数都会从全局 RNG 抽一次
    base_seed，shuffle 的 randperm 也发生在主进程，因此两种设置逐位相同。
    """
    acc0, w0 = _tiny_train_run(0)
    acc2, w2 = _tiny_train_run(2)
    assert acc0 == acc2
    assert w0 == w2


def test_train_epoch_device_side_accumulation_matches_reference():
    """device 侧累计与旧的每步 float()/int() 同步累计产生相同的 epoch 统计。"""
    from torch import nn
    from utils.evaluate import _test_epoch, _train_epoch

    torch.manual_seed(3)
    images = torch.randn(97, 3, 32, 32)
    labels = torch.arange(97) % 10
    loader = DataLoader(TensorDataset(images, labels), batch_size=16, shuffle=True)
    net = nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, 10))
    criterion = nn.CrossEntropyLoss()
    init_state = {k: v.clone() for k, v in net.state_dict().items()}

    torch.manual_seed(5)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.01, momentum=0.0)
    stats = _train_epoch(net, loader, criterion, optimizer, None, "cpu", 1, 0)

    # 参考实现：同样的初始权重与前向/反向，但逐 batch 用 float()/int() 同步累计。
    net_ref = nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, 10))
    net_ref.load_state_dict(init_state)
    torch.manual_seed(5)
    optimizer = torch.optim.SGD(net_ref.parameters(), lr=0.01, momentum=0.0)
    loader_ref = DataLoader(TensorDataset(images, labels), batch_size=16, shuffle=True)
    loss_sum = 0.0
    correct_sum = 0
    sample_sum = 0
    net_ref.train()
    for batch_images, batch_labels in loader_ref:
        optimizer.zero_grad(set_to_none=True)
        logits = net_ref(batch_images)
        loss = criterion(logits, batch_labels)
        loss.backward()
        optimizer.step()
        bs = batch_labels.shape[0]
        loss_sum += float(loss.detach()) * bs
        correct_sum += int(logits.detach().argmax(dim=1).eq(batch_labels).sum())
        sample_sum += bs
    assert stats["loss"] == loss_sum / sample_sum
    assert stats["top1"] == 100.0 * correct_sum / sample_sum

    test_stats = _test_epoch(net, DataLoader(
        TensorDataset(images, labels), batch_size=16), criterion, "cpu", 1, 0)
    net.eval()
    ref_loss, ref_correct, ref_n = 0.0, 0, 0
    with torch.no_grad():
        for batch_images, batch_labels in DataLoader(
                TensorDataset(images, labels), batch_size=16):
            logits = net(batch_images)
            loss = criterion(logits, batch_labels)
            bs = batch_labels.shape[0]
            ref_loss += float(loss) * bs
            ref_correct += int(logits.argmax(dim=1).eq(batch_labels).sum())
            ref_n += bs
    assert test_stats["loss"] == ref_loss / ref_n
    assert test_stats["top1"] == 100.0 * ref_correct / ref_n
