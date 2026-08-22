"""IDM: Improved Distribution Matching for Dataset Condensation."""

import json
from typing import List, Optional

import torch
import torch.nn.functional as F
from torch import nn

from model.embedder_pool import EmbedderPool
from model.nets import get_net
from registry import register_method
from utils.diffaugment import DiffAugmentParams, diff_augment_official_siamese

from .base import BaseDistiller
from .common import full_train_tensor, init_syn_from_real, real_batch_per_class
from .gradient_matching import SiameseDiffAugment


class IDMDistiller(BaseDistiller):
    """IDM's semi-trained model queue and multi-model distribution matching."""

    def __init__(self, args, dst_train, dst_test, device):
        super().__init__(args, dst_train, dst_test, device)
        info = self.cfg["dataset_info"]
        self.channel = int(info["channel"])
        self.num_classes = int(info["num_classes"])
        self.im_size = tuple(info["im_size"])
        self.ipc = int(self.cfg["ipc"])
        self.dcfg = self.cfg["distill"]
        self.generator = torch.Generator().manual_seed(int(self.cfg.get("seed", 0)))
        self.use_dsa = bool(self.cfg.get("dsa", True))
        self.diffaug_impl = str(self.cfg.get("diffaug_impl", "local"))
        self.syn_ce = bool(self.cfg.get("syn_ce", True))
        self.ce_weight = float(self.cfg.get("ce_weight", 0.5))
        self.official_aug_params = DiffAugmentParams()
        self.augment = SiameseDiffAugment(
            str(self.cfg["dsa_strategy"]),
            int(self.cfg["dsa_pad"]),
            self.generator,
        )
        self.targets = torch.as_tensor(dst_train.targets)

    def _augment_pair(
        self,
        real_images: torch.Tensor,
        synthetic_images: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.use_dsa:
            return real_images, synthetic_images
        if self.diffaug_impl == "official":
            return diff_augment_official_siamese(
                real_images,
                synthetic_images,
                str(self.cfg["dsa_strategy"]),
                self.generator,
                params=self.official_aug_params,
            )
        if self.diffaug_impl != "local":
            raise ValueError(f"Unknown diffaug_impl: {self.diffaug_impl}")
        params = self.augment.sample(*self.im_size)
        return self.augment.apply(real_images, params), self.augment.apply(
            synthetic_images, params
        )

    def _new_network(self) -> tuple[nn.Module, torch.optim.Optimizer]:
        net = get_net(
            self.cfg["model"], self.channel, self.num_classes, self.im_size
        ).to(self.device).train()
        optimizer = torch.optim.SGD(
            net.parameters(),
            lr=float(self.cfg["network_lr"]),
            momentum=float(self.cfg["network_momentum"]),
            weight_decay=float(self.cfg["network_weight_decay"]),
        )
        return net, optimizer

    def _random_real_batch(self, count: int) -> tuple[torch.Tensor, torch.Tensor]:
        if count <= 0:
            raise ValueError("IDM network_train_batch 必须为正数")
        indices = torch.randperm(len(self.dst_train), generator=self.generator)[:count]
        full = full_train_tensor(self.dst_train, device=self.device)
        images = full.index_select(0, indices.to(self.device))
        labels = self.targets[indices].long()
        return images, labels.to(self.device)

    def _easy_real_subset(
        self,
        net: nn.Module,
        images: torch.Tensor,
        class_idx: int,
    ) -> torch.Tensor:
        count = int(self.cfg["easy_real_topk"])
        if count <= 0 or images.shape[0] <= count or self.ipc != 1:
            return images
        with torch.no_grad():
            logits = net(images)
            labels = torch.full(
                (images.shape[0],), class_idx, dtype=torch.long, device=self.device)
            losses = F.cross_entropy(logits, labels, reduction="none")
        return images[losses.topk(k=count, largest=False).indices]

    def _distribution_loss(
        self,
        nets: List[nn.Module],
        meters: List[List[int]],
        real_images: torch.Tensor,
        synthetic_images: torch.Tensor,
        class_idx: int,
    ) -> torch.Tensor:
        total = synthetic_images.new_zeros(())
        for net, meter in zip(nets, meters):
            net.eval()
            net.requires_grad_(False)
            real_features = EmbedderPool.forward_embed(net, real_images).detach()
            synthetic_features = EmbedderPool.forward_embed(net, synthetic_images)
            loss = (
                real_features.mean(dim=0) - synthetic_features.mean(dim=0)
            ).pow(2).sum()
            if self.syn_ce:
                # Class-aware regularization (IDM Eq. 4): CE on synthetic images,
                # weighted by the sampled network's real-data training accuracy.
                logits = net(synthetic_images)
                if self.ipc > 1 or int(logits.detach().argmax()) != class_idx:
                    weight = meter[0] / meter[1] if meter[1] > 0 else 0.0
                    targets = torch.full(
                        (synthetic_images.shape[0],),
                        class_idx,
                        dtype=torch.long,
                        device=self.device,
                    )
                    loss = loss + self.ce_weight * weight * F.cross_entropy(
                        logits, targets)
            total = total + loss
        return total / len(nets)

    def _update_networks(
        self,
        nets: List[nn.Module],
        optimizers: List[torch.optim.Optimizer],
        meters: Optional[List[List[int]]] = None,
    ) -> None:
        selected = torch.randperm(len(nets), generator=self.generator)[
            :min(int(self.cfg["train_networks"]), len(nets))
        ].tolist()
        for index in selected:
            net = nets[index]
            optimizer = optimizers[index]
            net.requires_grad_(True).train()
            for _ in range(int(self.cfg["network_train_steps"])):
                real_images, labels = self._random_real_batch(
                    int(self.cfg["network_train_batch"]))
                optimizer.zero_grad(set_to_none=True)
                logits = net(real_images)
                loss = F.cross_entropy(logits, labels)
                loss.backward()
                optimizer.step()
                if meters is not None:
                    meters[index][0] += int(
                        (logits.detach().argmax(dim=1) == labels).sum())
                    meters[index][1] += int(labels.numel())

    def _refresh_network_pool(
        self,
        iteration: int,
        nets: List[nn.Module],
        optimizers: List[torch.optim.Optimizer],
        meters: Optional[List[List[int]]] = None,
    ) -> None:
        interval = int(self.cfg["network_generate_interval"])
        if interval <= 0:
            raise ValueError("IDM network_generate_interval 必须为正数")
        if (iteration - 1) % interval:
            return
        for _ in range(int(self.cfg["network_push_num"])):
            if len(nets) >= int(self.cfg["network_pool_size"]):
                nets.pop(0)
                optimizers.pop(0)
                if meters is not None:
                    meters.pop(0)
            net, optimizer = self._new_network()
            nets.append(net)
            optimizers.append(optimizer)
            if meters is not None:
                meters.append([0, 0])

    def distill(self):
        images, labels = init_syn_from_real(
            self.dst_train,
            self.num_classes,
            self.ipc,
            self.channel,
            self.im_size,
            generator=self.generator,
            init=str(self.cfg.get("init", "real")),
        )
        images = nn.Parameter(images.to(self.device))
        labels = labels.to(self.device)
        image_optimizer = torch.optim.SGD(
            [images],
            lr=float(self.dcfg["image_lr"]),
            momentum=float(self.dcfg["image_momentum"]),
        )
        networks: List[nn.Module] = []
        network_optimizers: List[torch.optim.Optimizer] = []
        network_meters: List[List[int]] = []
        for _ in range(int(self.cfg["initial_networks"])):
            net, optimizer = self._new_network()
            networks.append(net)
            network_optimizers.append(optimizer)
            network_meters.append([0, 0])

        # loss 只进 history：用 device 侧 float64 累加器（与 Python float 顺序累加
        # 逐位一致），打印点单次同步，循环结束后一次性物化并重建 history。
        loss_sums = []
        history_meta = []
        for iteration in range(1, int(self.dcfg["iterations"]) + 1):
            self._refresh_network_pool(
                iteration, networks, network_optimizers, network_meters)
            match_indices = torch.randperm(len(networks), generator=self.generator)[
                :min(int(self.cfg["match_networks"]), len(networks))
            ].tolist()
            matching_networks = [networks[index] for index in match_indices]
            matching_meters = [network_meters[index] for index in match_indices]
            real_by_class = real_batch_per_class(
                self.dst_train,
                self.num_classes,
                int(self.dcfg["batch_real_per_class"]),
                generator=self.generator,
                device=self.device,
            )

            loss_sum = torch.zeros((), dtype=torch.float64, device=self.device)
            for class_idx in range(self.num_classes):
                real_images = real_by_class[class_idx].to(self.device)
                synthetic_images = images[labels == class_idx]
                real_images, synthetic_images = self._augment_pair(
                    real_images, synthetic_images)
                real_images = self._easy_real_subset(
                    matching_networks[0], real_images, class_idx)

                image_optimizer.zero_grad(set_to_none=True)
                loss = self._distribution_loss(
                    matching_networks, matching_meters, real_images,
                    synthetic_images, class_idx)
                loss.backward()
                image_optimizer.step()
                loss_sum += loss.detach()

            self._update_networks(networks, network_optimizers, network_meters)
            meter_total = sum(meter[1] for meter in network_meters)
            net_acc = (sum(meter[0] for meter in network_meters) / meter_total
                       if meter_total > 0 else 0.0)
            loss_sums.append(loss_sum)
            history_meta.append((iteration, len(networks), net_acc))
            if iteration == 1 or iteration % int(self.dcfg["log_interval"]) == 0:
                print(
                    f"[idm {iteration}/{self.dcfg['iterations']}] "
                    f"loss={float(loss_sum) / self.num_classes:.4f} "
                    f"nets={len(networks)} net_acc={net_acc:.4f}"
                )

        loss_totals = torch.stack(loss_sums).cpu().tolist()
        history = [
            {
                "iter": iteration,
                "loss": loss_total / self.num_classes,
                "network_pool_size": pool_size,
                "net_acc": net_acc,
            }
            for (iteration, pool_size, net_acc), loss_total in zip(history_meta, loss_totals)
        ]
        with open(self.out_dir / "history.json", "w", encoding="utf-8") as file:
            json.dump(history, file, ensure_ascii=False, indent=1)
        return {
            "images": images.detach().cpu(),
            "labels": labels.detach().cpu(),
            "info": {
                "final_loss": history[-1]["loss"],
                "iterations": int(self.dcfg["iterations"]),
            },
        }


@register_method("idm", "distiller")
class IDM(IDMDistiller):
    """Registered IDM entrypoint."""
