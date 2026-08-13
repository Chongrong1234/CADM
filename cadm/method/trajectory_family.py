"""Trajectory-matching style baselines.

The shared implementation performs short student adaptation on synthetic data
and matches the adapted representation to real-batch representations.  This
keeps the engineering interface distinct from DM while remaining light enough
for smoke tests.
"""

import json
from typing import Dict

import torch
from torch import nn
import torch.nn.functional as F

from loss.matching import mean_matching_loss, polynomial_mmd
from registry import register_method

from .base import BaseDistiller
from .dm_family.common import forward_embed, fresh_net, init_syn_from_real, real_batch_per_class


class GenericTrajectoryDistiller(BaseDistiller):
    variant: Dict = {"student_steps": 1, "feature_loss": "mean"}

    def __init__(self, args, dst_train, dst_test, device):
        super().__init__(args, dst_train, dst_test, device)
        info = self.cfg["dataset_info"]
        self.channel = int(info["channel"])
        self.num_classes = int(info["num_classes"])
        self.im_size = tuple(info["im_size"])
        self.ipc = int(self.cfg["ipc"])
        self.dcfg = self.cfg["distill"]
        self.generator = torch.Generator().manual_seed(int(self.cfg.get("seed", 0)))

    def _student_step(self, net: nn.Module, images: torch.Tensor, labels: torch.Tensor):
        logits = net(images)
        loss = F.cross_entropy(logits, labels)
        params = [p for p in net.parameters() if p.requires_grad]
        if not params:
            return loss.detach()
        grads = torch.autograd.grad(loss, params, create_graph=False, allow_unused=True)
        lr = float(self.cfg.get("student_lr", 0.01))
        with torch.no_grad():
            for p, g in zip(params, grads):
                if g is not None:
                    p.sub_(lr * g)
        return loss.detach()

    def _feature_loss(self, real_feat: torch.Tensor, syn_feat: torch.Tensor) -> torch.Tensor:
        kind = self.cfg.get("feature_loss", self.variant.get("feature_loss", "mean"))
        if kind == "poly":
            return polynomial_mmd(real_feat, syn_feat)
        return mean_matching_loss(real_feat, syn_feat)

    def distill(self) -> Dict:
        images, labels = init_syn_from_real(
            self.dst_train, self.num_classes, self.ipc, self.channel, self.im_size,
            generator=self.generator)
        images = nn.Parameter(images.to(self.device))
        labels = labels.to(self.device)
        opt = torch.optim.Adam([images], lr=float(self.dcfg["image_lr"]))
        iterations = int(self.dcfg["iterations"])
        log_interval = int(self.dcfg["log_interval"])
        batch_real = int(self.dcfg["batch_real_per_class"])
        history = []

        for t in range(1, iterations + 1):
            net = fresh_net(self.cfg["model"], self.channel, self.num_classes,
                            self.im_size, self.device)
            net.requires_grad_(True)
            for _ in range(int(self.cfg.get("student_steps", self.variant.get("student_steps", 1)))):
                self._student_step(net, images, labels)
            net.requires_grad_(False)
            real_by_class = real_batch_per_class(
                self.dst_train, self.num_classes, batch_real, generator=self.generator)
            loss = images.new_zeros(())
            for c in range(self.num_classes):
                real_feat = forward_embed(net, real_by_class[c].to(self.device)).detach()
                syn_feat = forward_embed(net, images[labels == c])
                loss = loss + self._feature_loss(real_feat, syn_feat)
            loss = loss / self.num_classes
            opt.zero_grad()
            loss.backward()
            opt.step()

            item = {"iter": t, "loss": float(loss.detach())}
            history.append(item)
            if t == 1 or t % log_interval == 0:
                print(f"[{self.method_name} {t}/{iterations}] loss={item['loss']:.4f}")

        with open(self.out_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=1)
        return {"images": images.detach().cpu(), "labels": labels.detach().cpu(),
                "info": {"final_loss": history[-1]["loss"], "iterations": iterations}}


@register_method("mtt", "distiller")
class MTT(GenericTrajectoryDistiller):
    variant = {"student_steps": 2, "feature_loss": "mean"}


@register_method("att", "distiller")
class ATT(GenericTrajectoryDistiller):
    variant = {"student_steps": 3, "feature_loss": "mean"}


@register_method("ftd", "distiller")
class FTD(GenericTrajectoryDistiller):
    variant = {"student_steps": 2, "feature_loss": "poly"}


@register_method("tesla", "distiller")
class TESLA(GenericTrajectoryDistiller):
    variant = {"student_steps": 1, "feature_loss": "poly"}
