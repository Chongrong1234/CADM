"""方法基类：统一构造契约、产物目录与标准产物格式。

契约（所有方法一致）：
  - 构造：Method(cfg, dst_train, dst_test, device, dist_ctx=None)
      cfg        合并校验后的配置 dict（见 utils/config.py），含运行时注入的
                 cfg["dataset_info"] = {"channel", "im_size", "num_classes", "class_names"}；
      dst_train  真实训练集（torchvision 风格，需带 .targets；选择方法还要求可索引）；
      dst_test   真实测试集（选择方法可为 None）；
      device     "cpu" / "cuda"（DDP 下为按 local_rank 绑定的 "cuda:N"）；
      dist_ctx   utils.distributed.DistContext 或 None（默认单进程；
                 DDP 语义见 utils/distributed.py 模块 docstring）。
  - 子类只需实现 distill(self) -> dict：
      BaseDistiller 子类返回 {"images": Tensor[N,C,H,W], "labels": Tensor[N]}；
      BaseSelector  子类返回 {"indices": 一维整型 array-like}；
      两者都可附带 "info": dict（标量元数据，并入 meta.json，如 final_loss）。
  - run() 由基类实现：计时 → distill() → 校验/存产物 → 写 meta.json → 返回产物目录。

标准产物目录：results/{method}/{dataset}_ipc{ipc}_seed{seed}/
  - artifact.pt：distill() 返回的 dict（去掉 "info"），torch.save；
  - meta.json ：方法名、kind、dataset/ipc/seed、配置快照、耗时、info（最终 loss 等）。

run() 在调用 distill() 之前会设置 self.out_dir（Path），子类可用它存放
额外文件（如 history.json）；标准产物只有 artifact.pt 与 meta.json 两个。
"""

import json
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.distributed as dist

from utils.distributed import (
    RANK_SEED_STRIDE,
    DistContext,
    all_finite_across_ranks,
    shard_generator_for_rank,
    sync_gradients_,
)
from utils.profiling import nvtx_range


class BaseMethod(ABC):
    """两类方法的公共基类；不应直接注册，注册 BaseDistiller / BaseSelector。"""

    method_name: str = ""   # 由 register_method 写入
    method_kind: str = ""

    def __init__(self, args: Dict[str, Any], dst_train, dst_test, device: str,
                 dist_ctx: Optional[DistContext] = None):
        self.cfg = args
        self.dst_train = dst_train
        self.dst_test = dst_test
        self.device = device
        self.dist_ctx = dist_ctx
        self.out_dir: Path = Path()  # run() 开始后可用
        info = self.cfg.get("dataset_info", {})
        mean = info.get("mean")
        std = info.get("std")
        if mean is None or std is None:
            self.image_min = self.image_max = None
        else:
            mean_t = torch.as_tensor(mean, dtype=torch.float32, device=device)
            std_t = torch.as_tensor(std, dtype=torch.float32, device=device)
            self.image_min = ((0.0 - mean_t) / std_t).view(1, -1, 1, 1)
            self.image_max = ((1.0 - mean_t) / std_t).view(1, -1, 1, 1)

    def _autocast(self):
        """蒸馏前向/损失的 bf16 autocast 上下文。

        cfg["amp"]=True 且 CUDA 时启用（卷积/矩阵乘走 bf16 tensor core，
        归约类 op 按 autocast 规则保持 fp32）；默认 cfg 无 amp 键时为 no-op，
        数值与旧行为逐位一致。bf16 指数位宽同 fp32，无需 GradScaler。
        """
        enabled = bool(self.cfg.get("amp", False)) and torch.device(self.device).type == "cuda"
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=enabled)

    @property
    def _is_main(self) -> bool:
        """DDP 下仅 rank0 负责落盘/打印；单进程恒为 True。"""
        return self.dist_ctx is None or self.dist_ctx.is_main

    def _opt_step(self, optimizer: torch.optim.Optimizer) -> None:
        """``optimizer.step()`` 的 DDP 包装：先跨 rank 平均梯度再更新。

        单进程时与 ``optimizer.step()`` 完全等价（零通信、零数值差异）。
        调用方必须保证各 rank 的 ``_opt_step`` 调用序列一致（循环结构只能
        依赖配置，不能依赖 rank 本地数据；本地数值分支用 ``_shared_isfinite``
        对齐），否则集合通信会挂死。
        """
        if self.dist_ctx is not None and self.dist_ctx.world_size > 1:
            sync_gradients_(
                p for group in optimizer.param_groups for p in group["params"]
            )
        optimizer.step()

    def _shard_generator(self, gen: Optional[torch.Generator]) -> None:
        """DDP 采样分流：rank>0 重设生成器种子，rank0 保持原随机流。

        在合成数据初始化之后、采样循环之前调用（初始化要求各 rank 同 seed
        逐位一致；rank0 不重置，故 rank0 的采样流与单进程完全重合）。
        """
        if gen is not None and self.dist_ctx is not None and self.dist_ctx.world_size > 1:
            shard_generator_for_rank(gen, self.dist_ctx.rank)

    def _shard_seed(self, seed: int) -> int:
        """DDP 下为 rank>0 派生新种子；单进程与 rank0 返回原种子。"""
        if (
            self.dist_ctx is not None
            and self.dist_ctx.world_size > 1
            and self.dist_ctx.rank > 0
        ):
            return (int(seed) + RANK_SEED_STRIDE * self.dist_ctx.rank) % (2**63 - 1)
        return int(seed)

    def _shared_isfinite(self, value: float) -> bool:
        """各 rank 对 value 的 isfinite 取逻辑与（跳过坏 step 时保持通信一致）。"""
        return all_finite_across_ranks(self.dist_ctx, value)

    def _shared_mean(self, value: float) -> float:
        """DDP 下对标量取跨 rank 均值；单进程原样返回。"""
        ctx = self.dist_ctx
        if ctx is None or not ctx.enabled or ctx.world_size <= 1:
            return float(value)
        on_cuda = ctx.device.type == "cuda" and ctx.backend == "nccl"
        reduced = torch.tensor(
            [float(value)],
            dtype=torch.float64,
            device=ctx.device if on_cuda else torch.device("cpu"),
        )
        dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
        return float(reduced.item()) / ctx.world_size

    def _clamp_images(self, images: torch.Tensor) -> None:
        """Project image parameters back into the normalized pixel interval."""
        if self.image_min is None or self.image_max is None:
            return
        with torch.no_grad():
            images.copy_(torch.maximum(torch.minimum(images, self.image_max), self.image_min))

    @abstractmethod
    def distill(self) -> Dict[str, Any]:
        """执行方法主体，返回产物 dict（契约见模块 docstring）。"""

    @abstractmethod
    def _validate(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """校验并规范化产物；返回最终写入 artifact.pt 的 dict。"""

    def run(self) -> Path:
        cfg = self.cfg
        results_dir = Path(cfg.get("paths", {}).get("results_dir", "results"))
        run_tag = str(cfg.get("run_tag", "")).strip()
        if run_tag and any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for char in run_tag):
            raise ValueError("run_tag may contain only letters, digits, '_' and '-'")
        prefix = f"{run_tag}_" if run_tag else ""
        run_name = f"{prefix}{cfg['dataset']}_ipc{cfg['ipc']}_seed{cfg.get('seed', 0)}"
        self.out_dir = results_dir / self.method_name / run_name
        self.out_dir.mkdir(parents=True, exist_ok=True)

        t0 = time.time()
        with nvtx_range(f"{self.method_name}.distill", color="green"):
            result = self.distill()
        elapsed = time.time() - t0

        result = dict(result)
        info = result.pop("info", {}) or {}
        artifact = self._validate(result)
        if self.dist_ctx is not None:
            # 等所有 rank 完成蒸馏（梯度同步已保证合成数据一致），再由 rank0 落盘。
            self.dist_ctx.barrier()
        if not self._is_main:
            return self.out_dir
        torch.save(artifact, self.out_dir / "artifact.pt")

        meta = {
            "method": self.method_name,
            "kind": self.method_kind,
            "dataset": cfg["dataset"],
            "ipc": int(cfg["ipc"]),
            "seed": int(cfg.get("seed", 0)),
            "elapsed_seconds": round(elapsed, 3),
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "config": cfg,
            **{k: v for k, v in info.items()},
        }
        with open(self.out_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1, default=str)
        print(f"[{self.method_name}] 产物已写入 {self.out_dir}（用时 {elapsed:.1f}s）")
        return self.out_dir


class BaseDistiller(BaseMethod):
    """合成数据类方法：distill() 返回 {"images": [N,C,H,W], "labels": [N]}。"""

    def _validate(self, result: Dict[str, Any]) -> Dict[str, Any]:
        if "images" not in result or "labels" not in result:
            raise ValueError("distill() 必须返回 {'images', 'labels'}")
        images = torch.as_tensor(result["images"]).detach().cpu()
        labels = torch.as_tensor(result["labels"]).detach().cpu().long()
        if images.dim() != 4:
            raise ValueError(f"images 应为 [N,C,H,W]，实际形状 {tuple(images.shape)}")
        if labels.dim() != 1 or labels.shape[0] != images.shape[0]:
            raise ValueError("labels 应为一维且与 images 数量一致")
        return {**result, "images": images, "labels": labels}


class BaseSelector(BaseMethod):
    """子集选择类方法：distill() 返回 {"indices": 一维整型 array-like}。"""

    def _validate(self, result: Dict[str, Any]) -> Dict[str, Any]:
        if "indices" not in result:
            raise ValueError("distill() 必须返回 {'indices'}")
        indices = np.asarray(result["indices"], dtype=np.int64).ravel()
        n_train = len(self.dst_train)
        if indices.size == 0:
            raise ValueError("indices 为空")
        if indices.min() < 0 or indices.max() >= n_train:
            raise ValueError(f"indices 越界：训练集大小 {n_train}，"
                             f"indices ∈ [{indices.min()}, {indices.max()}]")
        return {**result, "indices": indices}
