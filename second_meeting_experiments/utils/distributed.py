"""DDP（torch.distributed）运行时公共基建。

约定：

- 单进程（未初始化 process group）时所有 helper 都是 no-op / 平凡值，
  数值路径与非分布式完全一致；
- 入口脚本用 ``setup_distributed`` 建 ``DistContext``，经构造参数传入方法
  （``BaseMethod(..., dist_ctx=ctx)``）；方法内部用 ``_opt_step`` /
  ``_shard_generator`` 等 helper 接入梯度同步与按 rank 采样分流；
- 蒸馏方法的梯度同步语义是 batch-ensemble DDP：各 rank 以同一 seed 初始化
  同一份合成数据，各自独立采样真实 batch 计算 loss，``optimizer.step()``
  前对全部优化参数的梯度做 all-reduce 平均（等价于放大真实侧集成批次）。
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Iterable, Optional

import torch
import torch.distributed as dist

# rank 采样分流的种子步长（与仓库既有派生种子习惯一致，如 seed + 100003）。
RANK_SEED_STRIDE = 100003


@dataclass
class DistContext:
    """一次运行的分布式上下文；``enabled=False`` 表示普通单进程。"""

    device: torch.device
    enabled: bool = False
    backend: Optional[str] = None
    rank: int = 0
    world_size: int = 1
    local_rank: int = 0

    @property
    def is_main(self) -> bool:
        """是否 rank0（负责落盘与打印）。"""
        return self.rank == 0

    def barrier(self) -> None:
        if self.enabled:
            dist.barrier()

    def cleanup(self) -> None:
        if self.enabled and dist.is_initialized():
            dist.destroy_process_group()


def setup_distributed(
    device: str,
    distributed: bool,
    backend: Optional[str] = None,
    local_rank: Optional[int] = None,
) -> DistContext:
    """按需初始化 process group，返回 DistContext。

    - 分布式由 ``distributed`` 参数或 ``WORLD_SIZE>1`` 环境触发；显式要求分布式
      但 ``WORLD_SIZE<2`` 时报错（提示用 torchrun 启动）。
    - CUDA 时按 local_rank 绑定 GPU；backend 默认 CUDA→nccl、CPU→gloo。
    """
    env_world_size = int(os.environ.get("WORLD_SIZE", "1"))
    enabled = bool(distributed or env_world_size > 1)
    if enabled and env_world_size < 2:
        raise RuntimeError("--distributed 需要用 torchrun --nproc_per_node=N 启动")

    rank = int(os.environ.get("RANK", "0"))
    resolved_local_rank = int(os.environ.get(
        "LOCAL_RANK",
        "0" if local_rank is None else str(local_rank),
    ))

    requested = torch.device(device)
    if requested.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("请求 --device cuda，但当前 PyTorch 看不到 GPU")
        if enabled:
            if resolved_local_rank >= torch.cuda.device_count():
                raise RuntimeError(
                    f"LOCAL_RANK={resolved_local_rank} 超出可见 GPU 数 "
                    f"{torch.cuda.device_count()}"
                )
            torch.cuda.set_device(resolved_local_rank)
            resolved_device = torch.device("cuda", resolved_local_rank)
        else:
            resolved_device = requested
    else:
        resolved_device = requested

    if enabled:
        resolved_backend = backend or ("nccl" if resolved_device.type == "cuda" else "gloo")
        dist.init_process_group(backend=resolved_backend)
        rank = dist.get_rank()
        env_world_size = dist.get_world_size()
    else:
        resolved_backend = None

    return DistContext(
        device=resolved_device,
        enabled=enabled,
        backend=resolved_backend,
        rank=rank,
        world_size=env_world_size,
        local_rank=resolved_local_rank,
    )


def sync_gradients_(params: Iterable[torch.Tensor]) -> int:
    """对所有非 None 梯度做跨 rank 平均（batch-ensemble DDP）。

    单进程 / 未初始化 process group 时为 no-op；返回参与 all-reduce 的张量数。
    """
    if not (dist.is_available() and dist.is_initialized()):
        return 0
    world_size = dist.get_world_size()
    if world_size < 2:
        return 0
    count = 0
    for param in params:
        if param.grad is not None:
            dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
            param.grad.div_(world_size)
            count += 1
    return count


def all_finite_across_ranks(ctx: Optional[DistContext], value: float) -> bool:
    """各 rank 对 ``value`` 的 isfinite 取逻辑与。

    用于"跳过坏 step"一类依赖本地数据的控制流：统一成所有 rank 一致的决定，
    避免部分 rank 跳过 all-reduce 导致集合通信挂死。单进程时就是本地判断。
    """
    finite = math.isfinite(float(value))
    if ctx is None or not ctx.enabled or ctx.world_size <= 1:
        return finite
    on_cuda = ctx.device.type == "cuda" and ctx.backend == "nccl"
    flag = torch.tensor(
        1.0 if finite else 0.0,
        device=ctx.device if on_cuda else torch.device("cpu"),
    )
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(flag.item() > 0.5)


def shard_generator_for_rank(gen: torch.Generator, rank: int) -> None:
    """rank>0 时把采样生成器重设为派生种子；rank0 不动，保持原随机流。

    须在合成数据初始化之后、采样循环之前调用（初始化依赖各 rank 同 seed
    逐位一致；rank0 不重置是为了让 rank0 的采样流与单进程完全重合）。
    """
    if rank > 0:
        gen.manual_seed((gen.initial_seed() + RANK_SEED_STRIDE * rank) % (2**63 - 1))


def add_distributed_args(parser) -> None:
    """给入口脚本添加统一的 DDP 参数（配合 setup_distributed 使用）。"""
    parser.add_argument("--distributed", action="store_true",
                        help="启用 DDP；请用 torchrun --nproc_per_node=N 启动")
    parser.add_argument("--ddp-backend", default=None,
                        help="DDP backend，默认 CUDA 用 nccl，CPU 用 gloo")
    parser.add_argument("--local-rank", "--local_rank", type=int, default=None)
