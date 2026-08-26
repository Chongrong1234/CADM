"""Random selector baseline: uniform per-class sampling without replacement."""

import torch

from registry import register_method

from .base import BaseSelector


@register_method("random", "selector")
class RandomSelector(BaseSelector):
    """Pick ``ipc`` random images per class, seeded by the config seed."""

    def distill(self):
        cfg = self.cfg
        info = cfg["dataset_info"]
        num_classes = int(info["num_classes"])
        ipc = int(cfg["ipc"])
        generator = torch.Generator().manual_seed(int(cfg.get("seed", 0)))
        targets = torch.as_tensor(self.dst_train.targets)
        indices = []
        for class_idx in range(num_classes):
            class_indices = torch.nonzero(targets == class_idx).flatten()
            if len(class_indices) < ipc:
                raise ValueError(
                    f"类别 {class_idx} 只有 {len(class_indices)} 个样本，"
                    f"无法无放回抽取 ipc={ipc}"
                )
            pick = torch.randperm(len(class_indices), generator=generator)[:ipc]
            indices.append(class_indices[pick])
        return {"indices": torch.cat(indices).numpy()}
