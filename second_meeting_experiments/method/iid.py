"""IID: Exploiting Inter-sample and Inter-feature Relations in Dataset Distillation."""

import json
from contextlib import contextmanager
from typing import Iterator, List

import torch
import torch.nn.functional as F
from torch import nn

from model.embedder_pool import EmbedderPool
from registry import register_method
from utils.profiling import nvtx_range

from .idm import IDMDistiller


@contextmanager
def _record_last_feature_map(net: nn.Module) -> Iterator[list[torch.Tensor]]:
    """Capture the final pooled feature map of the matching network.

    Official IID takes the output of the full feature extractor (after the
    last pooling layer) via ``embed_channel_avg`` and reshapes it to
    (B, C, H*W) local descriptors; hooking the last Conv2d instead would use
    pre-norm / pre-activation / pre-pool features.
    """
    target = getattr(net, "features", None)
    if target is None:
        convolutions = [module for module in net.modules() if isinstance(module, nn.Conv2d)]
        if not convolutions:
            raise ValueError("IID requires a convolutional embedding network")
        target = convolutions[-1]
    outputs = []
    hook = target.register_forward_hook(
        lambda _module, _inputs, output: outputs.append(output)
    )
    try:
        yield outputs
    finally:
        hook.remove()


def _embedding_and_local_features(
    net: nn.Module, images: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    with _record_last_feature_map(net) as maps:
        embedding = EmbedderPool.forward_embed(net, images)
    if not maps:
        raise RuntimeError("IID did not capture the final convolutional feature map")
    local = maps[-1]
    if local.ndim != 4:
        raise RuntimeError("IID final convolutional feature map must be four-dimensional")
    local = local.flatten(start_dim=2)
    return embedding, local


def _local_covariance(features: torch.Tensor) -> torch.Tensor:
    centered = features - features.mean(dim=0, keepdim=True)
    return torch.matmul(centered, centered.transpose(1, 2)).mean(dim=0)


def _partition_expand(images: torch.Tensor) -> torch.Tensor:
    """Official ``--aug`` expansion: split into quadrants, upsample each 2x."""
    half = images.shape[2] // 2
    quadrants = (
        images[:, :, :half, :half],
        images[:, :, half:, :half],
        images[:, :, :half, half:],
        images[:, :, half:, half:],
    )
    return torch.cat(
        [F.interpolate(quadrant, scale_factor=2, mode="bilinear") for quadrant in quadrants],
        dim=0,
    )


class IIDDistiller(IDMDistiller):
    """IDM distribution matching augmented with IID relation objectives."""

    def __init__(self, args, dst_train, dst_test, device, dist_ctx=None):
        super().__init__(args, dst_train, dst_test, device, dist_ctx=dist_ctx)
        pool = self.cfg["auxiliary_pool"]
        self.auxiliary_pool = EmbedderPool(
            pool["archs"],
            pool["checkpoint_epochs"],
            pool["ckpt_dir"],
            self.cfg["dataset"],
            self.channel,
            self.num_classes,
            self.im_size,
            device,
        )
        self.partition_augment = bool(self.cfg.get("partition_augment", False))
        self.syn_ce = bool(self.cfg.get("syn_ce", False))
        self.ce_weight = float(self.cfg.get("ce_weight", 0.5))

    def _iid_loss(
        self,
        nets: List[nn.Module],
        auxiliary_net: nn.Module,
        real_images: torch.Tensor,
        synthetic_images: torch.Tensor,
        synthetic_labels: torch.Tensor | None = None,
    ) -> torch.Tensor:
        total = synthetic_images.new_zeros(())
        for net in nets:
            net.eval()
            net.requires_grad_(False)
            real_embedding, real_local = _embedding_and_local_features(net, real_images)
            synthetic_embedding, synthetic_local = _embedding_and_local_features(
                net, synthetic_images)
            mean_loss = (
                real_embedding.detach().mean(dim=0) - synthetic_embedding.mean(dim=0)
            ).pow(2).sum()
            covariance_loss = (
                _local_covariance(real_local.detach()) - _local_covariance(synthetic_local)
            ).pow(2).sum()
            total = total + mean_loss + float(self.cfg["inter_feature_weight"]) * covariance_loss
            # Official --syn_ce: synthetic-batch cross-entropy under the matching
            # network, weighted by that network's cumulative real-data training
            # accuracy (percent; zero until the network's first update).
            if self.syn_ce and synthetic_labels is not None:
                correct = getattr(net, "_iid_real_correct", 0)
                seen = getattr(net, "_iid_real_total", 0)
                if seen > 0:
                    logits_syn = net(synthetic_images)
                    total = total + self.ce_weight * (100.0 * correct / seen) * F.cross_entropy(
                        logits_syn, synthetic_labels)

        auxiliary_embedding = EmbedderPool.forward_embed(auxiliary_net, synthetic_images)
        auxiliary_centered = auxiliary_embedding - auxiliary_embedding.mean(dim=0, keepdim=True)
        # Official class centralization accumulates the per-sample squared
        # distance (sum over samples), not the batch mean.
        dispersion = auxiliary_centered.pow(2).sum()
        return total / len(nets) + float(self.cfg["auxiliary_dispersion_weight"]) * dispersion

    def distill(self):
        images, labels = self._initial_images()
        image_optimizer = self._image_optimizer(images)
        networks, network_optimizers = self._initial_networks()
        # DDP：初始化完成后按 rank 分流真实数据采样与增广（专用生成器，rank>0 用
        # 派生种子，rank0 种子与单进程相同）。self.generator 不分流——初始化、
        # match/训练的网络选择与视角采样等结构随机须各 rank 逐位一致，否则
        # _opt_step 的集合通信序列会错位；拆分只在 DDP 下进行，单进程逐位不变。
        if self.dist_ctx is not None and self.dist_ctx.world_size > 1:
            self.data_generator = torch.Generator().manual_seed(
                self._shard_seed(int(self.cfg.get("seed", 0))))
            self.augment.generator = self.data_generator
        # loss 只进 history：用 device 侧 float64 累加器（与 Python float 顺序累加
        # 逐位一致），打印点单次同步，循环结束后一次性物化并重建 history。
        loss_sums = []
        history_meta = []
        for iteration in range(1, int(self.dcfg["iterations"]) + 1):
            self._refresh_network_pool(iteration, networks, network_optimizers)
            # match 的网络子集与辅助视角须各 rank 逐位一致，用不分流的 self.generator。
            match_indices = torch.randperm(len(networks), generator=self.generator)[
                :min(int(self.cfg["match_networks"]), len(networks))
            ].tolist()
            matching_networks = [networks[index] for index in match_indices]
            auxiliary_view = self.auxiliary_pool.sample_views(1, self.generator)[0]
            auxiliary_net = self.auxiliary_pool.get(auxiliary_view)
            real_by_class = self._real_batches()

            loss_sum = torch.zeros((), dtype=torch.float64, device=self.device)
            for class_idx in range(self.num_classes):
                real_images = real_by_class[class_idx].to(self.device)
                synthetic_images = images[labels == class_idx]
                synthetic_labels = None
                if self.partition_augment:
                    # Official --aug: quadruple effective samples before matching.
                    synthetic_images = _partition_expand(synthetic_images)
                    synthetic_labels = torch.full(
                        (synthetic_images.shape[0],), class_idx,
                        dtype=torch.long, device=self.device)
                image_optimizer.zero_grad(set_to_none=True)
                with nvtx_range(f"{self.method_name}.loss"), self._autocast():
                    real_images, synthetic_images = self._augment_pair(
                        real_images, synthetic_images)
                    real_images = self._easy_real_subset(
                        matching_networks[0], real_images, class_idx)
                    loss = self._iid_loss(
                        matching_networks,
                        auxiliary_net,
                        real_images,
                        synthetic_images,
                        synthetic_labels,
                    )
                with nvtx_range(f"{self.method_name}.backward"):
                    loss.backward()
                self._opt_step(image_optimizer)
                self._clamp_images(images)
                loss_sum += loss.detach()

            self._update_networks(networks, network_optimizers)
            view_name = self.auxiliary_pool.view_name(auxiliary_view)
            loss_sums.append(loss_sum)
            history_meta.append((iteration, view_name))
            if self._is_main and (
                    iteration == 1 or iteration % int(self.dcfg["log_interval"]) == 0):
                print(
                    f"[iid {iteration}/{self.dcfg['iterations']}] "
                    f"loss={float(loss_sum) / self.num_classes:.4f}"
                )

        loss_totals = torch.stack(loss_sums).cpu().tolist()
        history = [
            {"iter": iteration, "loss": loss_total / self.num_classes,
             "auxiliary_view": view_name}
            for (iteration, view_name), loss_total in zip(history_meta, loss_totals)
        ]
        result_images = images.detach().cpu()
        result_labels = labels.detach().cpu()
        if self.partition_augment:
            # Official IDM-family evaluation trains on the expanded set; the
            # expansion is deterministic, so materialize it in the artifact.
            result_images = _partition_expand(result_images)
            result_labels = result_labels.repeat(4)
        if self._is_main:
            with open(self.out_dir / "history.json", "w", encoding="utf-8") as file:
                json.dump(history, file, ensure_ascii=False, indent=1)
        return {
            "images": result_images,
            "labels": result_labels,
            "info": {
                "final_loss": history[-1]["loss"],
                "iterations": int(self.dcfg["iterations"]),
                "partition_augment": self.partition_augment,
            },
        }

    def _initial_images(self):
        from .common import init_syn_from_real

        if not self.partition_augment:
            images, labels = init_syn_from_real(
                self.dst_train,
                self.num_classes,
                self.ipc,
                self.channel,
                self.im_size,
                generator=self.generator,
                init=str(self.cfg.get("init", "real")),
            )
            return nn.Parameter(images.to(self.device)), labels.to(self.device)

        # Official --aug init: each synthetic image is a 2x2 tiling of
        # independently drawn class images, bilinearly downscaled by 0.5.
        targets = torch.as_tensor(self.dst_train.targets)
        labels = torch.arange(self.num_classes).repeat_interleave(self.ipc)
        height, width = self.im_size
        half_h, half_w = height // 2, width // 2
        images = torch.empty(self.num_classes * self.ipc, self.channel, height, width)
        for class_idx in range(self.num_classes):
            class_indices = torch.nonzero(targets == class_idx).flatten()
            if len(class_indices) < self.ipc:
                raise ValueError(f"类别 {class_idx} 样本不足 {self.ipc}，无法平铺初始化")
            for h_start, w_start in ((0, 0), (half_h, 0), (0, half_w), (half_h, half_w)):
                chosen = class_indices[
                    torch.randperm(len(class_indices), generator=self.generator)[:self.ipc]]
                source = torch.stack([self.dst_train[int(i)][0] for i in chosen])
                patch = F.interpolate(
                    source, size=(half_h, half_w), mode="bilinear", align_corners=False)
                images[class_idx * self.ipc:(class_idx + 1) * self.ipc,
                       :, h_start:h_start + half_h, w_start:w_start + half_w] = patch
        return nn.Parameter(images.to(self.device)), labels.to(self.device)

    def _image_optimizer(self, images: nn.Parameter) -> torch.optim.Optimizer:
        return torch.optim.SGD(
            [images],
            lr=float(self.dcfg["image_lr"]),
            momentum=float(self.dcfg["image_momentum"]),
        )

    def _initial_networks(self):
        networks = []
        optimizers = []
        for _ in range(int(self.cfg["initial_networks"])):
            net, optimizer = self._new_network()
            networks.append(net)
            optimizers.append(optimizer)
        return networks, optimizers

    def _update_networks(
        self,
        nets: List[nn.Module],
        optimizers: List[torch.optim.Optimizer],
    ) -> None:
        """IDM network update plus cumulative real-data accuracy tracking.

        The per-network counters feed the official --syn_ce weight (the
        matching network's training accuracy in percent).
        """
        # 训练子集的选择须各 rank 逐位一致（下方 _opt_step 的集合通信序列按此
        # 对齐），故用不分流的 self.generator；真实 batch 来自已分流的 data 流。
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
                with nvtx_range(f"{self.method_name}.net_loss"), self._autocast():
                    logits = net(real_images)
                    loss = F.cross_entropy(logits, labels)
                with nvtx_range(f"{self.method_name}.net_backward"):
                    loss.backward()
                # 网络吃 rank 本地的真实 batch：梯度跨 rank 平均后再更新。
                self._opt_step(optimizer)
                correct = int(logits.detach().argmax(dim=1).eq(labels).sum())
                net._iid_real_correct = getattr(net, "_iid_real_correct", 0) + correct
                net._iid_real_total = getattr(net, "_iid_real_total", 0) + labels.shape[0]

    def _real_batches(self):
        from .common import real_batch_per_class

        return real_batch_per_class(
            self.dst_train,
            self.num_classes,
            int(self.dcfg["batch_real_per_class"]),
            generator=self.data_generator,
            device=self.device,
        )


@register_method("iid", "distiller")
class IID(IIDDistiller):
    """Registered IID entrypoint."""
