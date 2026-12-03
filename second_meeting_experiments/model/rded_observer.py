"""Exact CIFAR ConvNet observer used by the official RDED implementation.

The module layout intentionally follows ``synthesize/models.py`` from the
official RDED repository (CVPR 2024, commit ``3f6453d``).  Keeping the
``layers.conv.*`` / ``layers.norm.*`` state-dict names makes the published
observer checkpoint load with ``strict=True`` instead of relying on an
architecture guess or a partial load.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Mapping

import torch
from torch import nn


class RDEDConvNetObserver(nn.Module):
    """Official RDED ConvNet with BN, ReLU, and average pooling."""

    def __init__(
        self,
        *,
        num_classes: int,
        channel: int = 3,
        im_size: tuple[int, int] = (32, 32),
        depth: int = 3,
        width: int = 128,
    ) -> None:
        super().__init__()
        if depth < 1 or width < 1:
            raise ValueError("RDED observer depth and width must be positive")
        height, image_width = (int(im_size[0]), int(im_size[1]))
        if height < 2**depth or image_width < 2**depth:
            raise ValueError("RDED observer input is too small for its pooling depth")

        layers = {"conv": [], "norm": [], "act": [], "pool": []}
        in_channels = int(channel)
        for _ in range(int(depth)):
            layers["conv"].append(
                nn.Conv2d(in_channels, int(width), kernel_size=3, padding=1)
            )
            layers["norm"].append(nn.BatchNorm2d(int(width), affine=True))
            layers["act"].append(nn.ReLU())
            layers["pool"].append(nn.AvgPool2d(kernel_size=2, stride=2))
            in_channels = int(width)
            height //= 2
            image_width //= 2

        self.depth = int(depth)
        self.net_norm = "batch"
        self.layers = nn.ModuleDict(
            {name: nn.ModuleList(values) for name, values in layers.items()}
        )
        self.classifier = nn.Linear(
            int(width) * height * image_width,
            int(num_classes),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = images
        for layer_index in range(self.depth):
            features = self.layers["conv"][layer_index](features)
            features = self.layers["norm"][layer_index](features)
            features = self.layers["act"][layer_index](features)
            features = self.layers["pool"][layer_index](features)
        return self.classifier(features.flatten(1))


def load_rded_observer_checkpoint(
    model: nn.Module,
    checkpoint_path: str,
    *,
    state_key: str,
) -> dict:
    """Load one explicitly declared RDED checkpoint schema, strictly.

    The official CIFAR checkpoints use ``state_key='model'``.  ``state_dict``
    and ``raw`` are supported only when the experiment configuration names
    them explicitly; the loader never guesses between schemas.
    """
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"missing RDED observer checkpoint: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if state_key == "raw":
        state = payload
    else:
        if not isinstance(payload, Mapping) or state_key not in payload:
            raise RuntimeError(
                f"RDED checkpoint {path} does not contain configured state key "
                f"{state_key!r}"
            )
        state = payload[state_key]
    if not isinstance(state, Mapping) or not state:
        raise RuntimeError(f"RDED checkpoint {path} has an invalid state dict")

    keys = [str(key) for key in state]
    stripped_module_prefix = bool(keys) and all(key.startswith("module.") for key in keys)
    if stripped_module_prefix:
        state = {str(key)[7:]: value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    return {
        "checkpoint": str(path),
        "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "state_key": state_key,
        "stripped_module_prefix": stripped_module_prefix,
    }


__all__ = ["RDEDConvNetObserver", "load_rded_observer_checkpoint"]
