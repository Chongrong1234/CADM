"""Generic distribution-matching distillers and named baselines.

The ImageBindDC lesson applied here is separation of concerns:
method classes are thin registrations, while the optimizer and loss pieces are
shared and configurable.  These implementations are intentionally lightweight
engineering baselines, not paper-perfect reproductions of every listed method.
"""

import json
from typing import Dict, Iterable, List

import torch
from torch import nn
import torch.nn.functional as F

from loss.cf import cf_discrepancy
from loss.matching import (class_gram_mismatch, covariance_mismatch,
                           energy_distance, mean_matching_loss,
                           polynomial_mmd, rbf_mmd, sliced_wasserstein)
from registry import register_method

from ..base import BaseDistiller
from .common import forward_embed, fresh_net, init_syn_from_real, real_batch_per_class


class GenericDMDistiller(BaseDistiller):
    """Shared optimizer for feature distribution matching methods."""

    variant: Dict = {"losses": ("mean",)}

    def __init__(self, args, dst_train, dst_test, device):
        super().__init__(args, dst_train, dst_test, device)
        info = self.cfg["dataset_info"]
        self.channel = int(info["channel"])
        self.num_classes = int(info["num_classes"])
        self.im_size = tuple(info["im_size"])
        self.ipc = int(self.cfg["ipc"])
        self.dcfg = self.cfg["distill"]
        self.generator = torch.Generator().manual_seed(int(self.cfg.get("seed", 0)))

    def _loss_names(self) -> List[str]:
        configured = self.cfg.get("losses")
        if configured:
            return list(configured)
        return list(self.variant.get("losses", ("mean",)))

    def _weights(self) -> Dict[str, float]:
        weights = {k: float(v) for k, v in self.variant.get("weights", {}).items()}
        weights.update({k: float(v) for k, v in self.cfg.get("loss_weights", {}).items()})
        return weights

    def _class_loss(self, real: torch.Tensor, syn: torch.Tensor, name: str) -> torch.Tensor:
        if name == "mean":
            return mean_matching_loss(real, syn)
        if name == "cov":
            return covariance_mismatch(real, syn)
        if name == "gram":
            return class_gram_mismatch(real, syn)
        if name == "poly":
            return polynomial_mmd(real, syn, degree=int(self.cfg.get("poly_degree", 2)))
        if name == "rbf":
            return rbf_mmd(real, syn)
        if name == "energy":
            return energy_distance(real, syn)
        if name == "sw":
            return sliced_wasserstein(
                real, syn, projections=int(self.cfg.get("sw_projections", 32)),
                generator=self.generator)
        if name == "cf":
            return float(self.cfg.get("cf_scale", 300.0)) * cf_discrepancy(
                real, syn, num_freqs=int(self.cfg.get("num_freqs", 256)),
                alpha=float(self.cfg.get("cf_alpha", 0.5)),
                beta=float(self.cfg.get("cf_beta", 0.5)))
        raise KeyError(f"未知 DM loss 组件 {name!r}")

    def _regularizer(self, images: torch.Tensor) -> torch.Tensor:
        reg = images.new_zeros(())
        tv_weight = float(self.cfg.get("tv_weight", 0.0))
        if tv_weight:
            dx = (images[:, :, :, 1:] - images[:, :, :, :-1]).abs().mean()
            dy = (images[:, :, 1:, :] - images[:, :, :-1, :]).abs().mean()
            reg = reg + tv_weight * (dx + dy)
        l2_weight = float(self.cfg.get("image_l2_weight", 0.0))
        if l2_weight:
            reg = reg + l2_weight * images.pow(2).mean()
        return reg

    def _maybe_augment(self, images: torch.Tensor) -> torch.Tensor:
        """Differentiable DSA-style light augmentation used by DSA/DSAC variants."""
        if not bool(self.cfg.get("dsa", False)):
            return images
        out = images
        if torch.rand((), generator=self.generator).item() < 0.5:
            out = torch.flip(out, dims=(3,))
        pad = int(self.cfg.get("dsa_pad", 4))
        if pad > 0:
            out = F.pad(out, (pad, pad, pad, pad), mode="reflect")
            max_off = pad * 2
            ox = int(torch.randint(0, max_off + 1, (), generator=self.generator).item())
            oy = int(torch.randint(0, max_off + 1, (), generator=self.generator).item())
            h, w = self.im_size
            out = out[:, :, oy:oy + h, ox:ox + w]
        return out

    def _step_loss(self, net: nn.Module, images: torch.Tensor, labels: torch.Tensor) -> Dict:
        batch_real = int(self.dcfg["batch_real_per_class"])
        real_by_class = real_batch_per_class(
            self.dst_train, self.num_classes, batch_real, generator=self.generator)
        syn_images = self._maybe_augment(images)
        losses = {name: images.new_zeros(()) for name in self._loss_names()}
        weights = self._weights()

        for c in range(self.num_classes):
            real_x = real_by_class[c].to(self.device)
            syn_x = syn_images[labels == c]
            real_feat = forward_embed(net, real_x).detach()
            syn_feat = forward_embed(net, syn_x)
            for name in losses:
                losses[name] = losses[name] + weights.get(name, 1.0) * self._class_loss(
                    real_feat, syn_feat, name)

        loss = sum(losses.values()) / self.num_classes + self._regularizer(images)
        return {"loss": loss, "parts": {k: float(v.detach()) / self.num_classes
                                        for k, v in losses.items()}}

    def distill(self) -> Dict:
        images, labels = init_syn_from_real(
            self.dst_train, self.num_classes, self.ipc, self.channel, self.im_size,
            generator=self.generator)
        images = nn.Parameter(images.to(self.device))
        labels = labels.to(self.device)
        opt = torch.optim.Adam([images], lr=float(self.dcfg["image_lr"]))
        iterations = int(self.dcfg["iterations"])
        log_interval = int(self.dcfg["log_interval"])
        history = []

        for t in range(1, iterations + 1):
            net = fresh_net(self.cfg["model"], self.channel, self.num_classes,
                            self.im_size, self.device)
            rec = self._step_loss(net, images, labels)
            loss = rec["loss"]
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                images.clamp_(float(self.cfg.get("clip_min", -10.0)),
                              float(self.cfg.get("clip_max", 10.0)))

            item = {"iter": t, "loss": float(loss.detach()), **rec["parts"]}
            history.append(item)
            if t == 1 or t % log_interval == 0:
                parts = " ".join(f"{k}={v:.4f}" for k, v in rec["parts"].items())
                print(f"[{self.method_name} {t}/{iterations}] loss={item['loss']:.4f} {parts}")

        with open(self.out_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=1)
        return {"images": images.detach().cpu(), "labels": labels.detach().cpu(),
                "info": {"final_loss": history[-1]["loss"], "iterations": iterations,
                         "losses": self._loss_names()}}


def _variant(losses: Iterable[str], **weights):
    return {"losses": tuple(losses), "weights": weights}


@register_method("dm", "distiller")
class DM(GenericDMDistiller):
    variant = _variant(["mean"])


@register_method("cafe", "distiller")
class CAFE(GenericDMDistiller):
    variant = _variant(["mean", "gram"], gram=0.25)


@register_method("cafe_dsa", "distiller")
class CAFEDSA(GenericDMDistiller):
    variant = _variant(["mean", "gram"], gram=0.25)

    def __init__(self, args, dst_train, dst_test, device):
        args = dict(args)
        args["dsa"] = True
        super().__init__(args, dst_train, dst_test, device)


@register_method("datadam", "distiller")
class DATADAM(GenericDMDistiller):
    variant = _variant(["mean", "cov"], cov=0.5)


@register_method("idm", "distiller")
class IDM(GenericDMDistiller):
    variant = _variant(["mean", "poly"], poly=0.25)


@register_method("m3d", "distiller")
class M3D(GenericDMDistiller):
    variant = _variant(["mean", "cov", "gram"], cov=0.25, gram=0.25)


@register_method("dance", "distiller")
class DANCE(GenericDMDistiller):
    variant = _variant(["mean", "energy"], energy=0.2)


@register_method("dsdm", "distiller")
class DSDM(GenericDMDistiller):
    variant = _variant(["mean", "sw"], sw=0.2)


@register_method("ncfm", "distiller")
class NCFM(GenericDMDistiller):
    variant = _variant(["cf"])


@register_method("iid", "distiller")
class IID(GenericDMDistiller):
    variant = _variant(["mean", "cov", "poly"], cov=0.25, poly=0.2)


@register_method("wmdd", "distiller")
class WMDD(GenericDMDistiller):
    variant = _variant(["mean", "rbf"], rbf=0.5)


@register_method("optical", "distiller")
class OPTICAL(GenericDMDistiller):
    variant = _variant(["mean", "cf", "gram"], cf=0.5, gram=0.2)
