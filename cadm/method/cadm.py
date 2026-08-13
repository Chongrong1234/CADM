"""CADM 方法：跨架构分布匹配（本项目主方法）。

CADMDistiller 是底层优化器（S = nn.Parameter + Adam 主循环），接口与历史版本一致；
CADMMethod 是注册进框架的方法类（"cadm"）：装配 EmbedderPool → 预计算 T 侧常量 →
驱动 CADMDistiller，产物为标准 artifact.pt（images+labels）。
"""

import json
import os
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from loss.cadm import class_means, cosine_gram, l_cadm, l_match
from model.embedder_pool import STAGES, EmbedderPool
from registry import register_method
from utils.precompute import precompute_targets

from .base import BaseDistiller


class CADMDistiller:
    """按 config 初始化 S（按类采样真实图）并执行 T_outer 步 Adam 优化。"""

    def __init__(self, cfg: dict, pool: EmbedderPool, targets: Dict, dst_train,
                 channel: int, num_classes: int, im_size: Tuple[int, int], device: str = "cpu"):
        self.cfg = cfg
        self.pool = pool
        self.targets = targets
        self.num_classes = num_classes
        self.device = device
        self.ipc = int(cfg["ipc"])
        self.lam = float(cfg["lambda_cadm"])
        self.M = int(cfg["pool"]["M"])
        dcfg = cfg["distill"]
        self.iterations = int(dcfg["iterations"])
        self.log_interval = int(dcfg["log_interval"])
        self.save_interval = int(dcfg["save_interval"])

        self.generator = torch.Generator().manual_seed(int(cfg.get("seed", 0)))

        # S：nn.Parameter，[num_classes*IPC, channel, H, W]，归一化像素空间
        self.labels = torch.arange(num_classes).repeat_interleave(self.ipc).to(device)
        images = self._init_images(dst_train, channel, im_size)
        self.S_init = images.clone()  # 供诊断/测试比对初始值
        self.S = nn.Parameter(images.to(device))
        self.opt = torch.optim.Adam([self.S], lr=float(dcfg["image_lr"]))

    def _init_images(self, dst_train, channel: int, im_size: Tuple[int, int]) -> torch.Tensor:
        """每类采 IPC 张真实图初始化；该类不足 IPC 张时有放回采样。"""
        if hasattr(dst_train, "targets"):
            all_targets = torch.as_tensor(dst_train.targets)
        else:
            all_targets = torch.tensor([dst_train[i][1] for i in range(len(dst_train))])
        images = torch.empty(self.num_classes * self.ipc, channel, *im_size)
        for c in range(self.num_classes):
            idx = torch.nonzero(all_targets == c).flatten()
            if len(idx) == 0:
                raise ValueError(f"类别 {c} 在训练集中没有样本，无法初始化 S")
            if len(idx) >= self.ipc:
                chosen = idx[torch.randperm(len(idx), generator=self.generator)[: self.ipc]]
            else:
                chosen = idx[torch.randint(len(idx), (self.ipc,), generator=self.generator)]
            for j, i in enumerate(chosen):
                images[c * self.ipc + j] = dst_train[int(i)][0]
        return images

    def save_syn(self, path: str, iteration: int) -> None:
        """存合成数据：images + labels + config + 迭代数。"""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save(
            {"images": self.S.detach().cpu(), "labels": self.labels.cpu(),
             "iteration": iteration, "config": self.cfg},
            path,
        )

    def run(self, save_dir: str) -> Tuple[str, List[dict]]:
        """T_outer 步循环：sample_step → 前向 3 个 embedder → L_match + λ·L_cadm → 只更新 S。

        每 log_interval 记录 loss 分量 / pairwise-anchor 分解 / 梯度冲突 cosθ；
        每 save_interval 与结束时存 .pt。返回 (最终存档路径, history)。
        """
        os.makedirs(save_dir, exist_ok=True)
        history: List[dict] = []
        t0 = time.time()
        for t in range(1, self.iterations + 1):
            stage_idx, sampled = self.pool.sample_step(self.M, self.generator)
            mu_syn, grams_syn, keys = [], [], []
            for arch_idx, net in sampled:
                feats = self.pool.forward_embed(net, self.S)  # ★ 严禁 no_grad：保留 ∇_S
                mu = class_means(feats, self.labels, self.num_classes)
                mu_syn.append(mu)
                grams_syn.append(cosine_gram(mu))
                keys.append((arch_idx, stage_idx))
            lm = l_match(mu_syn, [self.targets["mu"][k].to(self.device) for k in keys])
            lc, diag = l_cadm(grams_syn, self.targets["Gbar"][stage_idx].to(self.device))
            loss = lm + self.lam * lc

            cos_theta = float("nan")
            if t % self.log_interval == 0 or t == 1:
                # 梯度冲突诊断：∇L_match 与 ∇(λL_cadm) 的 cosine（不写入 .grad）
                g_match = torch.autograd.grad(lm, self.S, retain_graph=True)[0].flatten()
                g_cadm = torch.autograd.grad(self.lam * lc, self.S, retain_graph=True)[0].flatten()
                cos_theta = float(F.cosine_similarity(g_match, g_cadm, dim=0, eps=1e-12))

            self.opt.zero_grad()
            loss.backward()
            self.opt.step()

            rec = {
                "iter": t, "loss": float(loss), "l_match": float(lm), "l_cadm": float(lc),
                "pairwise": float(diag["pairwise"]), "anchor": float(diag["anchor"]),
                "cos_theta": cos_theta, "stage": stage_idx,
                "archs": [self.pool.arch_names[a] for a, _ in sampled],
            }
            history.append(rec)
            if t % self.log_interval == 0 or t == 1:
                print(f"[distill {t}/{self.iterations}] loss={rec['loss']:.4f} "
                      f"l_match={rec['l_match']:.4f} l_cadm={rec['l_cadm']:.4f} "
                      f"pairwise={rec['pairwise']:.4f} anchor={rec['anchor']:.4f} "
                      f"cosθ={cos_theta:+.3f} stage={stage_idx} archs={rec['archs']}")
            if t % self.save_interval == 0:
                self.save_syn(os.path.join(save_dir, f"syn_iter{t}.pt"), t)

        final_path = os.path.join(save_dir, "syn_final.pt")
        self.save_syn(final_path, self.iterations)
        with open(os.path.join(save_dir, "history.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=1)
        print(f"[distill] 完成，用时 {time.time() - t0:.1f}s，存档：{final_path}")
        return final_path, history


def build_pool(cfg: dict, channel: int, num_classes: int, im_size,
               device: str = "cpu") -> EmbedderPool:
    """按 cfg['pool'] 装配冻结 embedder 池：{ckpt_dir}/{dataset}/{arch}_{stage}.pt。

    cfg['allow_random_embedders'] 为真时，缺失的 ckpt 用随机初始化权重代替（仅调试）。
    """
    ckpt_dir = os.path.join(cfg["pool"]["ckpt_dir"], cfg["dataset"])
    allow_random = bool(cfg.get("allow_random_embedders", False))
    members = []
    for arch in cfg["pool"]["archs"]:
        ckpts = {}
        for stage in STAGES:
            path = os.path.join(ckpt_dir, f"{arch}_{stage}.pt")
            if not os.path.exists(path):
                if not allow_random:
                    raise FileNotFoundError(
                        f"缺少 {path}：请先运行 scripts/train_embedders.py，"
                        f"或 --override allow_random_embedders=true 用随机权重调试")
                print(f"[cadm] 警告：{path} 不存在，{arch}/{stage} 使用随机权重")
                path = None
            ckpts[stage] = path
        members.append((arch, ckpts))
    return EmbedderPool(members, channel, num_classes, im_size, device=device)


@register_method("cadm", "distiller")
class CADMMethod(BaseDistiller):
    """框架入口：装配池 → precompute（缓存）→ CADMDistiller 主循环。"""

    def __init__(self, args, dst_train, dst_test, device):
        super().__init__(args, dst_train, dst_test, device)
        info = self.cfg["dataset_info"]
        self.channel, self.num_classes = info["channel"], info["num_classes"]
        self.im_size = tuple(info["im_size"])
        self.pool = build_pool(self.cfg, self.channel, self.num_classes, self.im_size,
                               device=device)
        self.targets = precompute_targets(
            self.pool, dst_train, self.num_classes,
            batch_size=int(self.cfg["precompute"]["batch_size"]), device=device,
            cache_path=self.cfg["precompute"]["cache_path"].format(dataset=self.cfg["dataset"]),
            dataset_name=self.cfg["dataset"])

    def distill(self) -> Dict:
        distiller = CADMDistiller(self.cfg, self.pool, self.targets, self.dst_train,
                                  self.channel, self.num_classes, self.im_size,
                                  device=self.device)
        work_dir = str(self.out_dir / "cadm_run")  # 中间产物（syn_iter*.pt / history.json）
        _, history = distiller.run(work_dir)
        return {
            "images": distiller.S.detach().cpu(),
            "labels": distiller.labels.cpu(),
            "info": {"final_loss": history[-1]["loss"] if history else None,
                     "iterations": distiller.iterations},
        }
