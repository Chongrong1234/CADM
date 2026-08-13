"""Optimization-style condensation baselines.

These classes reuse the DM optimizer with variant-specific switches.  They are
kept as thin registrations so each paper-specific implementation can later
replace one class without changing config or scripts.
"""

from .dm_family.generic import GenericDMDistiller
from registry import register_method


@register_method("dc", "distiller")
class DC(GenericDMDistiller):
    variant = {"losses": ("mean",), "weights": {}}


@register_method("dsa", "distiller")
class DSA(GenericDMDistiller):
    variant = {"losses": ("mean",), "weights": {}}

    def __init__(self, args, dst_train, dst_test, device):
        args = dict(args)
        args["dsa"] = True
        super().__init__(args, dst_train, dst_test, device)


@register_method("idc", "distiller")
class IDC(GenericDMDistiller):
    variant = {"losses": ("mean", "cov"), "weights": {"cov": 0.25}}


@register_method("dream", "distiller")
class DREAM(GenericDMDistiller):
    variant = {"losses": ("mean", "gram"), "weights": {"gram": 0.3}}

    def __init__(self, args, dst_train, dst_test, device):
        args = dict(args)
        args.setdefault("tv_weight", 1e-4)
        super().__init__(args, dst_train, dst_test, device)


@register_method("dcc", "distiller")
class DCC(GenericDMDistiller):
    variant = {"losses": ("mean", "poly"), "weights": {"poly": 0.25}}


@register_method("dsac", "distiller")
class DSAC(GenericDMDistiller):
    variant = {"losses": ("mean", "cov", "gram"), "weights": {"cov": 0.2, "gram": 0.2}}

    def __init__(self, args, dst_train, dst_test, device):
        args = dict(args)
        args["dsa"] = True
        super().__init__(args, dst_train, dst_test, device)
