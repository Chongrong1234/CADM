"""端到端冒烟：2 架构 × 3 阶段（随机权重当 ckpt）+ FakeData + IPC=2 + 5 步蒸馏。

断言：loss 有限、S.grad 非零、S 数值被更新、存档可读。
"""

import torch
from torchvision import datasets, transforms

from method.cadm import CADMDistiller
from model.embedder_pool import EmbedderPool
from utils.precompute import precompute_targets

CIFAR10_MEAN = [0.4914, 0.4822, 0.4465]
CIFAR10_STD = [0.2470, 0.2435, 0.2616]


class BalancedFakeData(datasets.FakeData):
    """标签均衡的 FakeData：第 i 张标签为 i % num_classes，并提供 DeepCore 风格的 .targets。

    FakeData 原生标签在 __getitem__ 内即时随机生成、且不带 .targets 属性，
    这里子类化以保证每类恰好 size//num_classes 张（归一化像素空间与 DeepCore 一致）。
    """

    def __init__(self, size: int, image_size, num_classes: int, transform):
        super().__init__(size=size, image_size=image_size, num_classes=num_classes,
                         transform=transform)
        self.targets = torch.arange(num_classes).repeat(size // num_classes)

    def __getitem__(self, index):
        img, _ = super().__getitem__(index)
        return img, int(self.targets[index])


def test_smoke(tmp_path):
    torch.manual_seed(0)
    num_classes, ipc, iterations = 10, 2, 5
    tf = transforms.Compose([transforms.ToTensor(),
                             transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)])
    dst_train = BalancedFakeData(size=num_classes * 20, image_size=(3, 32, 32),
                                 num_classes=num_classes, transform=tf)

    # 2 架构（ConvNet3 + MLP）× 3 阶段，随机权重代替 ckpt（跳过训练）
    members = [(arch, {"early": None, "mid": None, "late": None})
               for arch in ("ConvNet3", "MLP")]
    pool = EmbedderPool(members, channel=3, num_classes=num_classes, im_size=(32, 32),
                        device="cpu")
    targets = precompute_targets(pool, dst_train, num_classes, batch_size=64,
                                 cache_path=None, dataset_name="FakeData")

    cfg = {
        "seed": 0, "ipc": ipc, "lambda_cadm": 1.0,
        "pool": {"M": 2},
        "distill": {"iterations": iterations, "image_lr": 0.1,
                    "log_interval": 1, "save_interval": iterations},
    }
    distiller = CADMDistiller(cfg, pool, targets, dst_train, channel=3,
                              num_classes=num_classes, im_size=(32, 32), device="cpu")
    final_path, history = distiller.run(str(tmp_path / "smoke"))

    # loss 有限
    assert len(history) == iterations
    for rec in history:
        assert torch.isfinite(torch.tensor(rec["loss"])), rec
        assert torch.isfinite(torch.tensor(rec["l_match"])), rec
        assert torch.isfinite(torch.tensor(rec["l_cadm"])), rec
    # S.grad 非零（梯度通路未被 no_grad 切断）
    assert distiller.S.grad is not None
    assert distiller.S.grad.abs().sum() > 0
    # S 数值被更新
    assert not torch.allclose(distiller.S.detach().cpu(), distiller.S_init)
    # 存档可读：images + labels + config + 迭代数
    data = torch.load(final_path, map_location="cpu", weights_only=True)
    assert data["images"].shape == (num_classes * ipc, 3, 32, 32)
    assert data["labels"].shape == (num_classes * ipc,)
    assert data["iteration"] == iterations
    assert data["config"]["ipc"] == ipc
    assert torch.isfinite(data["images"]).all()
