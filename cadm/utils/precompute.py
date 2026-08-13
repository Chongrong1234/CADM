"""一次性预计算 T 侧常量：μ_m(T_c)、G_m(T)、Ḡ_s(T)（embedder 冻结 ⇒ 全部为常量）。

缓存键含 dataset 名与池配置（架构、阶段、ckpt 路径+大小+mtime）的 sha1；
重新训练 embedder 后 ckpt 变化会致键失配、自动重算。
"""

import hashlib
import json
import os
from typing import Dict, Optional, Tuple

import torch
from torch.utils.data import DataLoader

from loss.cadm import cosine_gram
from model.embedder_pool import STAGES, EmbedderPool


def _pool_signature(pool: EmbedderPool, dataset_name: str, num_classes: int) -> str:
    """池配置指纹：数据集 + 架构名单 + 每个 ckpt 的路径/大小/mtime。"""
    payload = {
        "dataset": dataset_name,
        "num_classes": num_classes,
        "archs": pool.arch_names,
        "stages": list(STAGES),
        "ckpts": [],
    }
    for (a, s), path in sorted(pool.ckpt_paths.items()):
        if path is None:
            payload["ckpts"].append([a, s, None])
        else:
            st = os.stat(path)
            payload["ckpts"].append([a, s, path, st.st_size, int(st.st_mtime)])
    blob = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()


def precompute_targets(pool: EmbedderPool, dst_train, num_classes: int, batch_size: int,
                       device: str = "cpu", cache_path: Optional[str] = None,
                       dataset_name: str = "") -> Dict:
    """遍历池对全量 T 前向（no_grad：T 侧是常量），返回 {"mu", "G", "Gbar", "key"}。

    mu:   {(arch_idx, stage_idx): [C, d_m]}  类条件均值
    G:    {(arch_idx, stage_idx): [C, C]}    单 embedder 关系矩阵
    Gbar: {stage_idx: [C, C]}                阶段内跨架构共识目标 = mean_a G_{a,s}(T)
    """
    key = _pool_signature(pool, dataset_name, num_classes)
    if cache_path and os.path.exists(cache_path):
        cached = torch.load(cache_path, map_location="cpu", weights_only=True)
        if cached.get("key") == key:
            print(f"[precompute] 命中缓存：{cache_path}")
            return cached
        print(f"[precompute] 缓存键失配，重新计算：{cache_path}")

    loader = DataLoader(dst_train, batch_size=batch_size, shuffle=False)
    mu: Dict[Tuple[int, int], torch.Tensor] = {}
    G: Dict[Tuple[int, int], torch.Tensor] = {}
    Gbar: Dict[int, torch.Tensor] = {}
    for a, arch in enumerate(pool.arch_names):
        for s, stage in enumerate(STAGES):
            net = pool.get(a, s)
            sums = None
            counts = torch.zeros(num_classes, dtype=torch.long)
            with torch.no_grad():  # T 侧常量，允许 no_grad（与 S 侧相反）
                for x, y in loader:
                    feats = pool.forward_embed(net, x.to(device))
                    if sums is None:
                        sums = torch.zeros(num_classes, feats.shape[1], device=device)
                    sums.index_add_(0, y.to(device), feats)
                    counts += torch.bincount(y, minlength=num_classes).cpu()
            m = (sums / counts.clamp(min=1).unsqueeze(1).to(device=device, dtype=sums.dtype)).cpu()
            mu[(a, s)] = m
            G[(a, s)] = cosine_gram(m)
            print(f"[precompute] {arch}/{stage} 完成，μ 形状 {tuple(m.shape)}")
    for s in range(len(STAGES)):
        Gbar[s] = torch.stack([G[(a, s)] for a in range(pool.num_archs)]).mean(dim=0)

    targets = {"mu": mu, "G": G, "Gbar": Gbar, "key": key}
    if cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        torch.save(targets, cache_path)
        print(f"[precompute] 已写缓存：{cache_path}")
    return targets
