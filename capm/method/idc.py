"""IDC: Efficient Dataset Condensation via Efficient Synthetic-Data Parameterization."""

import json
from math import ceil

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from model.embedder_pool import EmbedderPool
from model.nets import get_net
from registry import register_method
from utils.diffaugment import DiffAugmentParams, diff_augment_official_siamese
from utils.profiling import nvtx_range

from .base import BaseDistiller
from .common import class_tensor_cache, full_train_tensor, init_syn_from_real, real_batch_per_class
from .gradient_matching import SiameseDiffAugment


class MultiFormation:
    """IDC's zoom decoder for compact synthetic image parameters."""

    def __init__(
        self,
        factor: int,
        decode_type: str,
        output_size: tuple[int, int],
        pad_value: float,
        generator: torch.Generator,
    ):
        if factor < 1:
            raise ValueError("IDC factor 必须不小于 1")
        if decode_type not in {"single", "multi", "bound"}:
            raise ValueError("IDC decode_type 必须为 single、multi 或 bound")
        self.factor = int(factor)
        self.decode_type = decode_type
        self.output_size = output_size
        self.pad_value = float(pad_value)
        self.generator = generator

    def _zoom(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        factor: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        height, width = images.shape[-2:]
        if height != width:
            raise ValueError("IDC zoom decoder 当前要求正方形图像")
        remainder = height % factor
        if remainder:
            pad = factor - remainder
            images = F.pad(images, (0, pad, 0, pad), value=self.pad_value)
        crop_size = ceil(height / factor)
        crops = []
        for row in range(factor):
            for col in range(factor):
                top = row * crop_size
                left = col * crop_size
                crops.append(images[:, :, top:top + crop_size, left:left + crop_size])
        decoded = F.interpolate(
            torch.cat(crops),
            size=self.output_size,
            mode="bilinear",
            align_corners=False,
        )
        return decoded, labels.repeat(factor * factor)

    def decode(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        bound: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.factor == 1:
            return images, labels
        if self.decode_type == "single":
            return self._zoom(images, labels, self.factor)
        if self.decode_type == "multi":
            decoded = [self._zoom(images, labels, factor)
                       for factor in range(1, self.factor + 1)]
            return torch.cat([item[0] for item in decoded]), torch.cat([item[1] for item in decoded])

        budget = images.shape[0]
        remaining = int(bound) - budget
        index = 0
        decoded_images = []
        decoded_labels = []
        for factor in range(self.factor, 0, -1):
            multiplier = factor * factor
            count = budget if factor == 1 else min(max(0, remaining // multiplier), budget)
            if count:
                output, output_labels = self._zoom(
                    images[index:index + count], labels[index:index + count], factor)
                decoded_images.append(output)
                decoded_labels.append(output_labels)
                index += count
                budget -= count
                remaining = int(bound) - sum(item.shape[0] for item in decoded_images) - budget
            if budget == 0:
                break
        return torch.cat(decoded_images), torch.cat(decoded_labels)

    def subsample(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        max_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if max_size > 0 and images.shape[0] > max_size:
            indices = torch.randperm(images.shape[0], generator=self.generator)[:max_size]
            images = images[indices.to(images.device)]
            labels = labels[indices.to(labels.device)]
        return images, labels


class IDCDistiller(BaseDistiller):
    """IDC with multi-formation decoding and its gradient-matching objective."""

    def __init__(self, args, dst_train, dst_test, device, dist_ctx=None):
        super().__init__(args, dst_train, dst_test, device, dist_ctx=dist_ctx)
        info = self.cfg["dataset_info"]
        self.channel = int(info["channel"])
        self.num_classes = int(info["num_classes"])
        self.im_size = tuple(info["im_size"])
        self.ipc = int(self.cfg["ipc"])
        self.dcfg = self.cfg["distill"]
        self.generator = torch.Generator().manual_seed(int(self.cfg.get("seed", 0)))
        self.use_dsa = bool(self.cfg.get("dsa", True))
        self.diffaug_impl = str(self.cfg.get("diffaug_impl", "local"))
        self.official_aug_params = DiffAugmentParams()
        self.decoder = MultiFormation(
            int(self.cfg["factor"]),
            str(self.cfg["decode_type"]),
            self.im_size,
            float(self.cfg["decoder_pad_value"]),
            self.generator,
        )
        self.augment = SiameseDiffAugment(
            str(self.cfg["dsa_strategy"]),
            int(self.cfg["dsa_pad"]),
            self.generator,
        )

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

    def _new_network(self) -> nn.Module:
        return get_net(
            self.cfg["model"], self.channel, self.num_classes, self.im_size
        ).to(self.device).train()

    def _sample_synthetic(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        class_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        selected = images[labels == class_idx]
        selected_labels = labels[labels == class_idx]
        decoded, decoded_labels = self.decoder.decode(
            selected,
            selected_labels,
            int(self.cfg["batch_syn_max"]),
        )
        return self.decoder.subsample(
            decoded,
            decoded_labels,
            int(self.cfg["batch_syn_max"]),
        )

    def _gradient_match(
        self,
        net: nn.Module,
        real_images: torch.Tensor,
        real_labels: torch.Tensor,
        synthetic_images: torch.Tensor,
        synthetic_labels: torch.Tensor,
    ) -> torch.Tensor:
        if not hasattr(net, "get_last_layer"):
            raise ValueError("IDC requires a network that exposes get_last_layer()")
        params = tuple(net.named_parameters())
        real_loss = F.cross_entropy(net(real_images), real_labels)
        real_grads = torch.autograd.grad(
            real_loss,
            tuple(parameter for _, parameter in params),
            create_graph=False,
        )
        synthetic_loss = F.cross_entropy(net(synthetic_images), synthetic_labels)
        synthetic_grads = torch.autograd.grad(
            synthetic_loss,
            tuple(parameter for _, parameter in params),
            create_graph=True,
        )
        total = synthetic_images.new_zeros(())
        last_layer_parameters = {
            id(parameter) for parameter in net.get_last_layer().parameters()
        }
        for (name, _), real_grad, synthetic_grad in zip(params, real_grads, synthetic_grads):
            if real_grad.ndim == 1 and not bool(self.cfg["match_bias"]):
                continue
            if id(dict(params)[name]) in last_layer_parameters and not bool(self.cfg["match_fc"]):
                continue
            if self.cfg["metric"] == "cos":
                real_flat = real_grad.detach().flatten()
                syn_flat = synthetic_grad.flatten()
                total = total + 1 - F.cosine_similarity(
                    real_flat.unsqueeze(0), syn_flat.unsqueeze(0), dim=1, eps=1e-8
                ).sum()
            elif self.cfg["metric"] == "l1":
                total = total + (real_grad.detach() - synthetic_grad).abs().sum()
            else:
                total = total + (real_grad.detach() - synthetic_grad).pow(2).sum()
        return total

    def _update_network_on_real(self, net: nn.Module, optimizer: torch.optim.Optimizer) -> None:
        count = int(self.cfg["net_update_real_per_class"])
        if count <= 0:
            return
        for _ in range(int(self.cfg["net_update_steps"])):
            real_by_class = real_batch_per_class(
                self.dst_train, self.num_classes, count, generator=self.generator,
                device=self.device)
            images = torch.cat([real_by_class[class_idx] for class_idx in range(self.num_classes)]).to(
                self.device)
            labels = torch.arange(self.num_classes, device=self.device).repeat_interleave(count)
            optimizer.zero_grad(set_to_none=True)
            with nvtx_range(f"{self.method_name}.loss"), self._autocast():
                loss = F.cross_entropy(net(images), labels)
            with nvtx_range(f"{self.method_name}.backward"):
                loss.backward()
            # 真实 batch 来自分流后的生成器（各 rank 不同），须跨 rank 平均梯度
            # 才能让各 rank 的网络参数保持一致。
            self._opt_step(optimizer)

    def _prepare_real_batches(self, net: nn.Module, iteration: int) -> None:
        del net, iteration
        self._real_by_class = real_batch_per_class(
            self.dst_train,
            self.num_classes,
            int(self.dcfg["batch_real_per_class"]),
            generator=self.generator,
            device=self.device,
        )

    def _real_images(self, class_idx: int) -> torch.Tensor:
        return self._real_by_class[class_idx].to(self.device)

    def _expanded_artifact(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        decoded_images = []
        decoded_labels = []
        for class_idx in range(self.num_classes):
            selected = images[labels == class_idx]
            selected_labels = labels[labels == class_idx]
            output, output_labels = self.decoder.decode(selected, selected_labels, bound=-1)
            decoded_images.append(output)
            decoded_labels.append(output_labels)
        return torch.cat(decoded_images).detach().cpu(), torch.cat(decoded_labels).detach().cpu()

    def distill(self):
        images, labels = init_syn_from_real(
            self.dst_train,
            self.num_classes,
            self.ipc,
            self.channel,
            self.im_size,
            generator=self.generator,
            init=str(self.cfg.get("init", "real")),
            factor=int(self.cfg.get("factor", 1)),
        )
        images = nn.Parameter(images.to(self.device))
        labels = labels.to(self.device)
        image_optimizer = torch.optim.SGD(
            [images],
            lr=float(self.dcfg["image_lr"]),
            momentum=float(self.dcfg["image_momentum"]),
        )
        # DDP：初始化完成后按 rank 分流真实数据采样（rank0 保持原随机流）；
        # 唯一生成器同时驱动真实采样、增广与合成子采样，一并分流（decoder 与
        # augment 持有同一对象引用，重设种子对它们同时生效）。
        self._shard_generator(self.generator)
        fix_iter = int(self.cfg["network_reinit_interval"])
        if fix_iter <= 0:
            raise ValueError("IDC network_reinit_interval 必须为正数")

        net = None
        network_optimizer = None
        # loss 只进 history：用 device 侧 float64 累加器（与 Python float 顺序累加
        # 逐位一致），打印点单次同步，循环结束后一次性物化并重建 history。
        loss_sums = []
        history_meta = []
        for iteration in range(1, int(self.dcfg["iterations"]) + 1):
            if net is None or (iteration - 1) % fix_iter == 0:
                net = self._new_network()
                network_optimizer = torch.optim.SGD(
                    net.parameters(),
                    lr=float(self.cfg["network_lr"]),
                    momentum=float(self.cfg["network_momentum"]),
                    weight_decay=float(self.cfg["network_weight_decay"]),
                )

            self._prepare_real_batches(net, iteration)
            loss_sum = torch.zeros((), dtype=torch.float64, device=self.device)
            for class_idx in range(self.num_classes):
                real_images = self._real_images(class_idx)
                real_labels = torch.full(
                    (real_images.shape[0],), class_idx, dtype=torch.long, device=self.device)
                synthetic_images, synthetic_labels = self._sample_synthetic(
                    images, labels, class_idx)

                image_optimizer.zero_grad(set_to_none=True)
                with nvtx_range(f"{self.method_name}.loss"), self._autocast():
                    real_images, synthetic_images = self._augment_pair(
                        real_images, synthetic_images)
                    loss = self._gradient_match(
                        net,
                        real_images,
                        real_labels,
                        synthetic_images,
                        synthetic_labels,
                    )
                with nvtx_range(f"{self.method_name}.backward"):
                    loss.backward()
                self._opt_step(image_optimizer)
                self._clamp_images(images)
                loss_sum += loss.detach()

            self._update_network_on_real(net, network_optimizer)
            expanded_ipc = int(self._sample_synthetic(images, labels, 0)[0].shape[0])
            loss_sums.append(loss_sum)
            history_meta.append((iteration, expanded_ipc))
            if self._is_main and (iteration == 1 or iteration % int(self.dcfg["log_interval"]) == 0):
                print(
                    f"[idc {iteration}/{self.dcfg['iterations']}] "
                    f"loss={float(loss_sum) / self.num_classes:.4f} "
                    f"expanded_ipc={expanded_ipc}"
                )

        loss_totals = torch.stack(loss_sums).cpu().tolist()
        history = [
            {"iter": iteration, "loss": loss_total / self.num_classes,
             "expanded_ipc": expanded_ipc}
            for (iteration, expanded_ipc), loss_total in zip(history_meta, loss_totals)
        ]
        output_images, output_labels = self._expanded_artifact(images, labels)
        if self._is_main:
            with open(self.out_dir / "history.json", "w", encoding="utf-8") as file:
                json.dump(history, file, ensure_ascii=False, indent=1)
        return {
            "images": output_images,
            "labels": output_labels,
            "info": {
                "final_loss": history[-1]["loss"],
                "iterations": int(self.dcfg["iterations"]),
                "stored_ipc": self.ipc,
                "expanded_samples": int(output_images.shape[0]),
            },
        }


@register_method("idc", "distiller")
class IDC(IDCDistiller):
    """Registered IDC entrypoint."""


class DREAMDistiller(IDCDistiller):
    """DREAM replaces random real batches with K-means representatives."""

    def __init__(self, args, dst_train, dst_test, device, dist_ctx=None):
        super().__init__(args, dst_train, dst_test, device, dist_ctx=dist_ctx)
        self._representative_indices = None
        self._representative_refreshes = 0

    def _class_features(self, net: nn.Module, class_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        targets = torch.as_tensor(self.dst_train.targets)
        indices = torch.nonzero(targets == class_idx).flatten()
        images = class_tensor_cache(
            self.dst_train, self.num_classes, device=self.device)[class_idx]
        loader = DataLoader(
            images,
            batch_size=int(self.cfg["representative_feature_batch"]),
            shuffle=False,
        )
        features = []
        was_training = net.training
        net.eval()
        with torch.no_grad():
            for batch in loader:
                features.append(EmbedderPool.forward_embed(net, batch.to(self.device)).cpu())
        net.train(was_training)
        return indices, torch.cat(features)

    def _representatives(self, net: nn.Module, class_idx: int) -> torch.Tensor:
        indices, features = self._class_features(net, class_idx)
        count = int(self.dcfg["batch_real_per_class"])
        if count > features.shape[0]:
            raise ValueError(
                f"DREAM 类别 {class_idx} 只有 {features.shape[0]} 个样本，"
                f"小于 batch_real_per_class={count}"
            )
        centers = features[
            torch.randperm(features.shape[0], generator=self.generator)[:count]
        ].clone()
        for _ in range(int(self.cfg["representative_kmeans_iterations"])):
            assignment = torch.cdist(features, centers).square().argmin(dim=1)
            cluster_sizes = torch.bincount(assignment, minlength=count)
            if torch.any(cluster_sizes == 0):
                raise RuntimeError("DREAM K-means 产生空簇")
            sums = features.new_zeros(count, features.shape[1])
            sums.index_add_(0, assignment, features)
            centers = sums / cluster_sizes.unsqueeze(1)
        medoids = torch.cdist(centers, features).square().argmin(dim=1)
        return indices[medoids]

    def _prepare_real_batches(self, net: nn.Module, iteration: int) -> None:
        interval = int(self.cfg["representative_interval"])
        if interval <= 0:
            raise ValueError("DREAM representative_interval 必须为正数")
        if self._representative_indices is None or (iteration - 1) % interval == 0:
            self._representative_indices = {
                class_idx: self._representatives(net, class_idx)
                for class_idx in range(self.num_classes)
            }
            self._representative_refreshes += 1
        full = full_train_tensor(self.dst_train)
        self._real_by_class = {
            class_idx: full.index_select(0, self._representative_indices[class_idx])
            for class_idx in range(self.num_classes)
        }

    def distill(self):
        result = super().distill()
        result.setdefault("info", {})["representative_refreshes"] = self._representative_refreshes
        return result


@register_method("dream", "distiller")
class DREAM(DREAMDistiller):
    """DREAM: Efficient Dataset Distillation by Representative Matching."""
