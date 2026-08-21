"""Frozen cross-architecture checkpoint pool."""

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
from torch import nn

from .nets import get_net

ViewKey = Tuple[int, int]


class EmbedderPool:
    """Load every configured architecture/checkpoint view and freeze it."""

    def __init__(
        self,
        archs: Sequence[str],
        checkpoint_epochs: Sequence[int],
        checkpoint_dir: str,
        dataset_name: str,
        channel: int,
        num_classes: int,
        im_size,
        device: str,
    ):
        if not archs:
            raise ValueError("pool.archs 不能为空")
        if not checkpoint_epochs:
            raise ValueError("pool.checkpoint_epochs 不能为空")

        self.arch_names = list(archs)
        self.checkpoint_epochs = [int(epoch) for epoch in checkpoint_epochs]
        self.device = torch.device(device)
        self.ckpt_paths: Dict[ViewKey, str] = {}
        self.nets: Dict[ViewKey, nn.Module] = {}

        root = Path(checkpoint_dir) / dataset_name
        for arch_idx, arch in enumerate(self.arch_names):
            for checkpoint_idx, epoch in enumerate(self.checkpoint_epochs):
                path = root / f"{arch}_epoch{epoch}.pt"
                # Every configured view must exist before distillation starts.
                if not path.exists():
                    raise FileNotFoundError(f"缺少 checkpoint：{path}")
                state = torch.load(path, map_location="cpu", weights_only=True)
                net = get_net(arch, channel, num_classes, im_size)
                net.load_state_dict(state["state_dict"])
                net.requires_grad_(False)
                net.eval()
                net.to(self.device)

                key = (arch_idx, checkpoint_idx)
                self.ckpt_paths[key] = str(path)
                self.nets[key] = net

    @property
    def views(self) -> List[ViewKey]:
        return list(self.nets)

    def get(self, view: ViewKey) -> nn.Module:
        return self.nets[view]

    def view_name(self, view: ViewKey) -> str:
        arch_idx, checkpoint_idx = view
        return f"{self.arch_names[arch_idx]}_epoch{self.checkpoint_epochs[checkpoint_idx]}"

    def find_view(self, arch: str, checkpoint_epoch: int) -> ViewKey:
        return (
            self.arch_names.index(arch),
            self.checkpoint_epochs.index(int(checkpoint_epoch)),
        )

    def epoch_view_weights(
        self,
        *,
        alpha: float = 0.0,
        floor: float = 0.0,
    ) -> torch.Tensor:
        """Return normalized view probabilities with equal mass per architecture."""
        if alpha < 0.0:
            raise ValueError("epoch weighting alpha must be non-negative")
        if floor < 0.0:
            raise ValueError("epoch weighting floor must be non-negative")
        epochs = torch.as_tensor(self.checkpoint_epochs, dtype=torch.float64)
        max_epoch = epochs.max().clamp_min(1.0)
        checkpoint_weights = floor + (epochs / max_epoch).pow(alpha)
        weights = checkpoint_weights.repeat(len(self.arch_names))
        return weights / weights.sum()

    def sample_views(
        self,
        count: int,
        generator: torch.Generator,
        weights: torch.Tensor | None = None,
    ) -> List[ViewKey]:
        if weights is None:
            indices = torch.randint(len(self.views), (count,), generator=generator)
        else:
            weights = torch.as_tensor(weights, dtype=torch.float64, device="cpu")
            if weights.shape != (len(self.views),):
                raise ValueError(
                    f"view weights must have shape {(len(self.views),)}, "
                    f"got {tuple(weights.shape)}"
                )
            if not torch.isfinite(weights).all() or torch.any(weights < 0):
                raise ValueError("view weights must be finite and non-negative")
            if float(weights.sum()) <= 0.0:
                raise ValueError("view weights must have positive sum")
            indices = torch.multinomial(
                weights / weights.sum(),
                count,
                replacement=True,
                generator=generator,
            )
        return [self.views[int(index)] for index in indices]

    @staticmethod
    def forward_embed(net: nn.Module, images: torch.Tensor) -> torch.Tensor:
        """Keep the image-to-feature autograd path while network weights stay frozen."""
        # The recorder exposes embeddings without detaching the image gradient.
        with net.embedding_recorder:
            net(images)
            return net.embedding_recorder.embedding
