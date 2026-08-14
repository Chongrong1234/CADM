"""Cross-architecture prototype-matching dataset distillation."""

import json
import os
import time
from typing import Dict, List, Tuple

import torch
from torch import nn

from loss.capm import class_mean_loss, nearest_prototype_loss
from model.embedder_pool import EmbedderPool, ViewKey


def build_embedder_pool(
    cfg: dict,
    channel: int,
    num_classes: int,
    im_size: Tuple[int, int],
    device: str,
) -> EmbedderPool:
    pool_cfg = cfg["pool"]
    return EmbedderPool(
        archs=pool_cfg["archs"],
        checkpoint_epochs=pool_cfg["checkpoint_epochs"],
        checkpoint_dir=pool_cfg["ckpt_dir"],
        dataset_name=cfg["dataset"],
        channel=channel,
        num_classes=num_classes,
        im_size=im_size,
        device=device,
    )


class CAPMDistiller:
    """Optimize synthetic images against independently sampled checkpoint views."""

    def __init__(
        self,
        cfg: dict,
        pool: EmbedderPool,
        targets: Dict,
        dataset,
        channel: int,
        num_classes: int,
        im_size: Tuple[int, int],
        device: str,
    ):
        self.cfg = cfg
        self.pool = pool
        self.targets = targets
        self.dataset = dataset
        self.num_classes = num_classes
        self.ipc = int(cfg["ipc"])
        self.device = torch.device(device)
        self.lambda_np = float(cfg["lambda_np"])
        self.iterations = int(cfg["distill"]["iterations"])
        self.log_interval = int(cfg["distill"]["log_interval"])
        self.save_interval = int(cfg["distill"]["save_interval"])
        self.generator = torch.Generator().manual_seed(int(cfg["seed"]))

        self.labels = torch.arange(num_classes).repeat_interleave(self.ipc)
        images = self._initialize_images(channel, im_size)
        self.S_init = images.clone()
        self.S = nn.Parameter(images.to(self.device))
        self.optimizer = torch.optim.Adam(
            [self.S],
            lr=float(cfg["distill"]["image_lr"]),
        )

    def _reference_view(self) -> ViewKey:
        initialization = self.cfg["initialization"]
        return self.pool.find_view(
            initialization["target_arch"],
            initialization["target_checkpoint_epoch"],
        )

    def _initialize_images(
        self,
        channel: int,
        im_size: Tuple[int, int],
    ) -> torch.Tensor:
        indices = self.targets["views"][self._reference_view()]["medoid_indices"]
        images = torch.empty(self.num_classes * self.ipc, channel, *im_size)
        for class_idx in range(self.num_classes):
            for prototype_idx in range(self.ipc):
                dataset_idx = int(indices[class_idx, prototype_idx])
                images[class_idx * self.ipc + prototype_idx] = self.dataset[dataset_idx][0]
        return images

    def _target(self, view: ViewKey, class_idx: int) -> Dict[str, torch.Tensor]:
        target = self.targets["views"][view]
        return {
            "feature_mean": target["feature_mean"].to(self.device),
            "feature_std": target["feature_std"].to(self.device),
            "class_mean": target["class_means"][class_idx].to(self.device),
            "prototypes": target["prototypes"][class_idx].to(self.device),
        }

    def _class_loss(self, view: ViewKey, class_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = class_idx * self.ipc
        images = self.S[start:start + self.ipc]
        target = self._target(view, class_idx)
        features = self.pool.forward_embed(self.pool.get(view), images)
        # Normalize in this view's fixed real-data coordinate system.
        features = (features - target["feature_mean"]) / target["feature_std"]
        dm_loss = class_mean_loss(features, target["class_mean"])
        np_loss = nearest_prototype_loss(features, target["prototypes"])
        return dm_loss, np_loss

    def save_syn(self, path: str, iteration: int) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save(
            {
                "images": self.S.detach().cpu(),
                "labels": self.labels,
                "iteration": iteration,
                "config": self.cfg,
            },
            path,
        )

    def run(self, save_dir: str) -> tuple[str, List[dict]]:
        os.makedirs(save_dir, exist_ok=True)
        history: List[dict] = []
        started = time.time()

        for iteration in range(1, self.iterations + 1):
            # Classes sample independently so every step covers multiple views.
            sampled_views = self.pool.sample_views(self.num_classes, self.generator)
            self.optimizer.zero_grad(set_to_none=True)
            dm_total = 0.0
            np_total = 0.0
            for class_idx, view in enumerate(sampled_views):
                dm_loss, np_loss = self._class_loss(view, class_idx)
                ((dm_loss + self.lambda_np * np_loss) / self.num_classes).backward()
                dm_total += float(dm_loss.detach())
                np_total += float(np_loss.detach())
            self.optimizer.step()

            record = {
                "iter": iteration,
                "loss": (dm_total + self.lambda_np * np_total) / self.num_classes,
                "l_dm": dm_total / self.num_classes,
                "l_np": np_total / self.num_classes,
                "views": [self.pool.view_name(view) for view in sampled_views],
            }
            history.append(record)
            if iteration == 1 or iteration % self.log_interval == 0:
                print(
                    f"[capm {iteration}/{self.iterations}] "
                    f"loss={record['loss']:.4f} "
                    f"l_dm={record['l_dm']:.4f} "
                    f"l_np={record['l_np']:.4f}"
                )
            if iteration % self.save_interval == 0:
                self.save_syn(os.path.join(save_dir, f"syn_iter{iteration}.pt"), iteration)

        final_path = os.path.join(save_dir, "syn_final.pt")
        self.save_syn(final_path, self.iterations)
        with open(os.path.join(save_dir, "history.json"), "w", encoding="utf-8") as file:
            json.dump(history, file, ensure_ascii=False, indent=1)
        print(f"[capm] complete, seconds={time.time() - started:.1f}, path={final_path}")
        return final_path, history
