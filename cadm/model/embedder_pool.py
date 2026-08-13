"""Embedder 池：N 架构 × 3 学习阶段（early/mid/late），全部冻结但保留对输入的梯度通路。"""

from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn

from .nets import get_net

STAGES: Tuple[str, str, str] = ("early", "mid", "late")


class EmbedderPool:
    """装配 [(arch_name, {stage: ckpt 路径或 None}), ...] 描述的冻结 embedder 池。

    ckpt 为 None 表示使用随机初始化权重（仅用于冒烟测试）。
    """

    def __init__(self, members: Sequence[Tuple[str, Dict[str, Optional[str]]]],
                 channel: int, num_classes: int, im_size, device: str = "cpu"):
        if not members:
            raise ValueError("embedder 池至少需要一个架构")
        self.device = device
        self.arch_names: List[str] = [m[0] for m in members]
        self.ckpt_paths: Dict[Tuple[int, int], Optional[str]] = {}
        self.nets: List[Dict[str, nn.Module]] = []
        for arch_idx, (arch, ckpts) in enumerate(members):
            stage_nets: Dict[str, nn.Module] = {}
            for stage_idx, stage in enumerate(STAGES):
                net = get_net(arch, channel, num_classes, im_size)
                path = ckpts.get(stage)
                if path is not None:
                    state = torch.load(path, map_location="cpu", weights_only=True)
                    net.load_state_dict(state["state_dict"])
                net.requires_grad_(False)  # 参数冻结
                net.eval()                 # BN/Dropout 固定
                net.to(device)
                stage_nets[stage] = net
                self.ckpt_paths[(arch_idx, stage_idx)] = path
            self.nets.append(stage_nets)

    @property
    def num_archs(self) -> int:
        return len(self.nets)

    @property
    def num_stages(self) -> int:
        return len(STAGES)

    def get(self, arch_idx: int, stage_idx: int) -> nn.Module:
        return self.nets[arch_idx][STAGES[stage_idx]]

    @staticmethod
    def forward_embed(net: nn.Module, x: torch.Tensor) -> torch.Tensor:
        """前向并取 penultimate 嵌入。

        ★ 刻意不包 torch.no_grad()：参数虽已冻结（requires_grad=False），
        但必须保留 x 的 autograd 通路以得到 ∇_S。no_grad 会切断它（历史 bug）。
        """
        with net.embedding_recorder:
            net(x)
            return net.embedding_recorder.embedding

    def sample_step(self, M: int, generator: Optional[torch.Generator] = None):
        """每步采样：先抽阶段 s ~ Uniform{0,1,2}，再无放回抽 min(M, 池大小) 个架构。

        返回 (stage_idx, [(arch_idx, net), ...])；只需前向返回的这些 embedder。
        """
        M = min(M, self.num_archs)
        stage_idx = int(torch.randint(0, self.num_stages, (1,), generator=generator).item())
        perm = torch.randperm(self.num_archs, generator=generator)[:M]
        return stage_idx, [(int(a), self.get(int(a), stage_idx)) for a in perm]
