"""轻量性能剖析工具：NVTX 标注 + torch.profiler，配合 Nsight Systems 定位瓶颈。

两层机制，每次运行都内置：

1. NVTX 区间（``nvtx_range``）——始终开启，开销可忽略（微秒级）。
   在 Nsight Systems 下运行时自动出现在时间轴上：

       nsys profile -t cuda,nvtx,osrt -o logs/profiling/timeline \
           --force-overwrite true python scripts/run_capm.py --config ...

2. torch.profiler（``profile_run``）——按需深度剖析，算子级开销表 + Chrome trace。
   通过环境变量 ``CAPM_PROFILE=1`` 或入口脚本的 ``--profile`` 开启，
   产物写入 ``CAPM_PROFILE_DIR``（默认 ``logs/profiling/``）。

未安装 ``nvtx`` 包时所有标注自动退化为 no-op，不影响正常训练。
"""

import os
import sys
import time
from contextlib import contextmanager

try:
    import nvtx
except ImportError:  # pragma: no cover - nvtx 未安装时退化为 no-op
    nvtx = None

_ENV_FLAG = "CAPM_PROFILE"
_ENV_DIR = "CAPM_PROFILE_DIR"


@contextmanager
def nvtx_range(name: str, color: str = None):
    """NVTX 区间上下文管理器；nvtx 未安装时为 no-op。

    使用静态名字（如 ``"capm.dm_loss"``），便于 nsys 按名字聚合统计。
    """
    if nvtx is None:
        yield
        return
    if color is None:
        nvtx.push_range(name)
    else:
        nvtx.push_range(name, color=color)
    try:
        yield
    finally:
        nvtx.pop_range()


def profiling_enabled(enabled=None) -> bool:
    """显式参数优先，其次读环境变量 CAPM_PROFILE。"""
    if enabled is not None:
        return bool(enabled)
    return os.environ.get(_ENV_FLAG, "").strip().lower() in {"1", "true", "yes", "on"}


def profiling_dir(default=None) -> str:
    return os.environ.get(_ENV_DIR) or default or os.path.join("logs", "profiling")


@contextmanager
def profile_run(name: str = "run", enabled=None, out_dir: str = None, row_limit: int = 15):
    """torch.profiler 上下文；未启用时 yield None 并直接跳过。

    启用时（``--profile`` 或 ``CAPM_PROFILE=1``）在退出时打印 top 算子表，
    并把 Chrome trace 写到 ``out_dir``（可用 tensorboard / chrome://tracing 打开）。
    """
    if not profiling_enabled(enabled):
        yield None
        return

    import torch
    from torch.profiler import ProfilerActivity, profile

    out_dir = profiling_dir(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    activities = [ProfilerActivity.CPU]
    has_cuda = torch.cuda.is_available()
    if has_cuda:
        activities.append(ProfilerActivity.CUDA)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    trace_path = os.path.join(out_dir, f"{name}_{stamp}.trace.json.gz")
    print(f"[profiling] torch.profiler 已开启，trace -> {trace_path}")
    with profile(activities=activities) as prof:
        yield prof
    sort_key = "self_cuda_time_total" if has_cuda else "self_cpu_time_total"
    try:
        table = prof.key_averages().table(sort_by=sort_key, row_limit=row_limit)
    except KeyError:
        table = prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=row_limit)
    print(f"[profiling] top ops by {sort_key}:\n{table}")
    prof.export_chrome_trace(trace_path)
    print(f"[profiling] chrome trace 已写入 {trace_path}")


def nsys_hint(out: str = "logs/profiling/timeline") -> str:
    """生成当前进程的 nsys 复现命令（用于启动时打印提示）。"""
    cmd = " ".join(sys.argv)
    return (
        f"nsys profile -t cuda,nvtx,osrt -o {out} --force-overwrite true python {cmd}"
    )


def print_profiling_banner(prefix: str = "[profiling]") -> None:
    """每次运行打印一次：标注已开启，以及如何抓时间轴 / 开深度剖析。"""
    print(
        f"{prefix} NVTX 区间已开启（nsys 时间轴可见）。\n"
        f"{prefix} 抓时间轴: {nsys_hint()}\n"
        f"{prefix} 算子级剖析: 加 --profile 或 CAPM_PROFILE=1（trace 写入 CAPM_PROFILE_DIR，默认 logs/profiling/）"
    )
