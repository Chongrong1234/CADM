"""IID: Exploiting Inter-sample and Inter-feature Relations in Dataset Distillation."""

import json
from contextlib import contextmanager
from typing import Iterator, List

import torch
import torch.nn.functional as F
from torch import nn

from model.embedder_pool import EmbedderPool
from registry import register_method

from .idm import IDMDistiller


@contextmanager
def _record_last_feature_map(net: nn.Module) -> Iterator[list[torch.Tensor]]:
    convolutions = [module for module in net.modules() if isinstance(module, nn.Conv2d)]
    if not convolutions:
        raise ValueError("IID requires a convolutional embedding network")
    outputs = []
    hook = convolutions[-1].register_forward_hook(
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


class IIDDistiller(IDMDistiller):
    """IDM distribution matching augmented with IID relation objectives."""

    def __init__(self, args, dst_train, dst_test, device):
        super().__init__(args, dst_train, dst_test, device)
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

    def _iid_loss(
        self,
        nets: List[nn.Module],
        auxiliary_net: nn.Module,
        real_images: torch.Tensor,
        synthetic_images: torch.Tensor,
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

        auxiliary_embedding = EmbedderPool.forward_embed(auxiliary_net, synthetic_images)
        auxiliary_centered = auxiliary_embedding - auxiliary_embedding.mean(dim=0, keepdim=True)
        dispersion = auxiliary_centered.pow(2).sum(dim=1).mean()
        return total / len(nets) + float(self.cfg["auxiliary_dispersion_weight"]) * dispersion

    def distill(self):
        images, labels = self._initial_images()
        image_optimizer = self._image_optimizer(images)
        networks, network_optimizers = self._initial_networks()
        history = []
        for iteration in range(1, int(self.dcfg["iterations"]) + 1):
            self._refresh_network_pool(iteration, networks, network_optimizers)
            match_indices = torch.randperm(len(networks), generator=self.generator)[
                :min(int(self.cfg["match_networks"]), len(networks))
            ].tolist()
            matching_networks = [networks[index] for index in match_indices]
            auxiliary_view = self.auxiliary_pool.sample_views(1, self.generator)[0]
            auxiliary_net = self.auxiliary_pool.get(auxiliary_view)
            real_by_class = self._real_batches()

            losses = []
            for class_idx in range(self.num_classes):
                real_images = real_by_class[class_idx].to(self.device)
                synthetic_images = images[labels == class_idx]
                params = self.augment.sample(*self.im_size)
                real_images = self.augment.apply(real_images, params)
                synthetic_images = self.augment.apply(synthetic_images, params)
                real_images = self._easy_real_subset(
                    matching_networks[0], real_images, class_idx)

                image_optimizer.zero_grad(set_to_none=True)
                loss = self._iid_loss(
                    matching_networks,
                    auxiliary_net,
                    real_images,
                    synthetic_images,
                )
                loss.backward()
                image_optimizer.step()
                losses.append(float(loss.detach()))

            self._update_networks(networks, network_optimizers)
            record = {
                "iter": iteration,
                "loss": sum(losses) / self.num_classes,
                "auxiliary_view": self.auxiliary_pool.view_name(auxiliary_view),
            }
            history.append(record)
            if iteration == 1 or iteration % int(self.dcfg["log_interval"]) == 0:
                print(
                    f"[iid {iteration}/{self.dcfg['iterations']}] "
                    f"loss={record['loss']:.4f}"
                )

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

    def _initial_images(self):
        from .common import init_syn_from_real

        images, labels = init_syn_from_real(
            self.dst_train,
            self.num_classes,
            self.ipc,
            self.channel,
            self.im_size,
            generator=self.generator,
        )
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

    def _real_batches(self):
        from .common import real_batch_per_class

        return real_batch_per_class(
            self.dst_train,
            self.num_classes,
            int(self.dcfg["batch_real_per_class"]),
            generator=self.generator,
        )


@register_method("iid", "distiller")
class IID(IIDDistiller):
    """Registered IID entrypoint."""
