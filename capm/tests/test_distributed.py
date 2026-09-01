"""DDP 基建（utils/distributed.py 与 BaseMethod 的 DDP helpers）单元测试。"""

import os
import socket
import subprocess
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from method.base import BaseDistiller
from utils.distributed import (
    RANK_SEED_STRIDE,
    DistContext,
    all_finite_across_ranks,
    setup_distributed,
    shard_generator_for_rank,
    sync_gradients_,
)


class _DummyDistiller(BaseDistiller):
    """最小 distiller：只为触发 BaseMethod 的 helper 与 run() 契约。"""

    def distill(self):
        return {
            "images": torch.zeros(1, 3, 4, 4),
            "labels": torch.zeros(1, dtype=torch.long),
        }


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_setup_distributed_single_process_defaults():
    ctx = setup_distributed("cpu", distributed=False)
    assert not ctx.enabled
    assert (ctx.rank, ctx.world_size, ctx.local_rank) == (0, 1, 0)
    assert ctx.is_main
    ctx.barrier()  # no-op
    ctx.cleanup()  # no-op


def test_sync_gradients_noop_without_process_group():
    param = torch.nn.Parameter(torch.ones(3))
    param.grad = torch.full((3,), 2.0)
    assert sync_gradients_([param]) == 0
    assert torch.equal(param.grad, torch.full((3,), 2.0))


def test_shard_generator_rank0_keeps_stream():
    sharded = torch.Generator().manual_seed(123)
    reference = torch.Generator().manual_seed(123)
    shard_generator_for_rank(sharded, rank=0)
    assert torch.equal(
        torch.randint(100, (16,), generator=sharded),
        torch.randint(100, (16,), generator=reference),
    )

    other = torch.Generator().manual_seed(123)
    shard_generator_for_rank(other, rank=1)
    assert other.initial_seed() == (123 + RANK_SEED_STRIDE) % (2**63 - 1)


def test_all_finite_single_process():
    assert all_finite_across_ranks(None, 1.0)
    assert not all_finite_across_ranks(None, float("nan"))
    ctx = DistContext(device=torch.device("cpu"))
    assert all_finite_across_ranks(ctx, 0.5)
    assert not all_finite_across_ranks(ctx, float("inf"))


def test_base_method_ddp_helpers_single_process(tmp_path):
    cfg = {"dataset": "TOY", "ipc": 1, "seed": 7,
           "paths": {"results_dir": str(tmp_path)}}
    method = _DummyDistiller(cfg, None, None, "cpu")
    assert method._is_main
    assert method._shard_seed(42) == 42

    param = torch.nn.Parameter(torch.ones(2))
    optimizer = torch.optim.SGD([param], lr=1.0)
    param.grad = torch.ones(2)
    method._opt_step(optimizer)  # 无 process group：无通信，等价于裸 step
    assert torch.equal(param.data, torch.zeros(2))

    assert method._shared_isfinite(1.0)
    assert not method._shared_isfinite(float("nan"))


def _opt_step_worker(rank: int, world_size: int, port: int) -> None:
    """gloo 两进程：_opt_step 跨 rank 平均梯度且各 rank 参数保持一致。"""
    import torch.distributed as dist

    from utils.distributed import setup_distributed  # noqa: F401  (env 入口路径一致性)

    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size
    )
    try:
        ctx = DistContext(
            device=torch.device("cpu"), enabled=True, backend="gloo",
            rank=rank, world_size=world_size, local_rank=rank,
        )
        cfg = {"dataset": "TOY", "ipc": 1, "seed": 7, "paths": {"results_dir": "results"}}
        method = _DummyDistiller(cfg, None, None, "cpu", dist_ctx=ctx)

        torch.manual_seed(1234)  # 两 rank 相同的参数初始化
        param = torch.nn.Parameter(torch.randn(4, 4))
        reference_init = param.detach().clone()
        optimizer = torch.optim.SGD([param], lr=0.5)

        param.grad = torch.full((4, 4), float(rank))  # rank 本地梯度不同
        method._opt_step(optimizer)
        expected_grad = (world_size - 1) / 2.0
        assert torch.allclose(
            param.data, reference_init - 0.5 * torch.full((4, 4), expected_grad)
        ), "梯度未被跨 rank 平均"

        # 再次 step 后两 rank 参数必须逐位一致（all_gather 交叉验证）
        param.grad = torch.full((4, 4), float(rank))
        method._opt_step(optimizer)
        gathered = [torch.zeros(4, 4) for _ in range(world_size)]
        dist.all_gather(gathered, param.data)
        for other in gathered[1:]:
            assert torch.equal(gathered[0], other), "各 rank 参数漂移"

        # _shard_seed / _shard_generator 的 rank 语义
        base = torch.Generator().manual_seed(99)
        method._shard_generator(base)
        if rank == 0:
            assert base.initial_seed() == 99
        else:
            assert base.initial_seed() != 99
        assert method._shard_seed(7) == (7 if rank == 0 else 7 + RANK_SEED_STRIDE)
        assert method._shared_isfinite(1.0)
    finally:
        dist.destroy_process_group()


def test_opt_step_two_ranks_gloo():
    port = _free_port()
    torch.multiprocessing.spawn(_opt_step_worker, args=(2, port), nprocs=2, join=True)


def _cifar10_available() -> bool:
    try:
        from dataset.paths import resolve_data_path

        return os.path.isdir(resolve_data_path("CIFAR10"))
    except Exception:
        return False


@pytest.mark.skipif(not _cifar10_available(), reason="CIFAR10 数据集不在本机")
def test_run_method_distributed_dm_end_to_end(tmp_path):
    """torchrun 2 进程 gloo/CPU 跑 DM 两步：产物仅 rank0 落盘且形状正确。"""
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cmd = [
        sys.executable, "-m", "torch.distributed.run",
        "--nproc_per_node=2", f"--master_port={_free_port()}",
        os.path.join("scripts", "run_method.py"),
        "--method", "dm", "--device", "cpu", "--distributed",
        "--override", "ipc=1",
        "--override", "distill.iterations=2",
        "--override", "distill.batch_real_per_class=2",
        "--override", "distill.log_interval=1",
        "--override", f"paths.results_dir={tmp_path}",
    ]
    completed = subprocess.run(
        cmd, cwd=project_root, capture_output=True, text=True, timeout=600
    )
    assert completed.returncode == 0, completed.stderr[-3000:]
    artifact = tmp_path / "dm" / "CIFAR10_ipc1_seed42" / "artifact.pt"
    assert artifact.is_file(), completed.stdout[-2000:]
    data = torch.load(artifact, map_location="cpu", weights_only=True)
    assert data["images"].shape == (10, 3, 32, 32)
    assert data["labels"].shape == (10,)
