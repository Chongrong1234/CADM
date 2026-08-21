"""NCFM: Dataset Distillation with Neural Characteristic Function Matching."""

import json

import torch
import torch.nn.functional as F
from torch import nn

from model.embedder_pool import EmbedderPool
from registry import register_method
from utils.diffaugment import DiffAugmentParams, diff_augment_official_siamese

from .base import BaseDistiller
from .common import init_syn_from_real, real_batch_per_class
from .gradient_matching import SiameseDiffAugment
from .idc import MultiFormation


class FrequencyCritic(nn.Module):
    """Neural sampler for characteristic-function frequency arguments."""

    def __init__(self, feature_dim: int, hidden_dim: int):
        super().__init__()
        self.feature_dim = feature_dim
        self.network = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, feature_dim),
        )
        self.log_scale = nn.Parameter(torch.zeros(feature_dim))

    def forward(self, count: int, generator: torch.Generator, device: torch.device) -> torch.Tensor:
        noise = torch.randn(
            count,
            self.feature_dim,
            generator=generator,
            dtype=self.log_scale.dtype,
        ).to(device)
        return self.network(noise) + noise * self.log_scale.exp()


def _ncfd(
    real: torch.Tensor,
    synthetic: torch.Tensor,
    frequencies: torch.Tensor,
    amplitude_weight: float,
    phase_weight: float,
) -> torch.Tensor:
    """Neural characteristic-function discrepancy in the complex plane."""
    real = F.normalize(real, dim=1, eps=1e-8)
    synthetic = F.normalize(synthetic, dim=1, eps=1e-8)
    real_projection = frequencies @ real.T
    synthetic_projection = frequencies @ synthetic.T
    real_cos = real_projection.cos().mean(dim=1)
    real_sin = real_projection.sin().mean(dim=1)
    synthetic_cos = synthetic_projection.cos().mean(dim=1)
    synthetic_sin = synthetic_projection.sin().mean(dim=1)
    real_amplitude = torch.sqrt(real_cos.square() + real_sin.square() + 1e-12)
    synthetic_amplitude = torch.sqrt(synthetic_cos.square() + synthetic_sin.square() + 1e-12)
    amplitude = (real_amplitude - synthetic_amplitude).square()
    phase = 2 * (
        real_amplitude * synthetic_amplitude
        - real_cos * synthetic_cos
        - real_sin * synthetic_sin
    )
    return torch.sqrt(
        amplitude_weight * amplitude + phase_weight * phase.clamp_min(1e-12)
    ).mean()


class NCFMDistiller(BaseDistiller):
    """Minimize NCFD over images while maximizing it over neural frequencies."""

    def __init__(self, args, dst_train, dst_test, device):
        super().__init__(args, dst_train, dst_test, device)
        info = self.cfg["dataset_info"]
        self.channel = int(info["channel"])
        self.num_classes = int(info["num_classes"])
        self.im_size = tuple(info["im_size"])
        self.ipc = int(self.cfg["ipc"])
        self.dcfg = self.cfg["distill"]
        self.generator = torch.Generator().manual_seed(int(self.cfg.get("seed", 0)))
        self.use_dsa = bool(self.cfg.get("dsa", False))
        self.diffaug_impl = str(self.cfg.get("diffaug_impl", "local"))
        self.official_aug_params = DiffAugmentParams()
        self.augment = SiameseDiffAugment(
            str(self.cfg.get("dsa_strategy", "color_crop_cutout_flip_scale_rotate")),
            int(self.cfg.get("dsa_pad", 4)),
            self.generator,
        )
        self.decoder = MultiFormation(
            int(self.cfg.get("factor", 1)),
            str(self.cfg.get("decode_type", "single")),
            self.im_size,
            float(self.cfg.get("decoder_pad_value", 0.0)),
            self.generator,
        )
        pool = self.cfg["pool"]
        self.pool = EmbedderPool(
            pool["archs"],
            pool["checkpoint_epochs"],
            pool["ckpt_dir"],
            self.cfg["dataset"],
            self.channel,
            self.num_classes,
            self.im_size,
            device,
        )
        self.critics: dict[tuple[int, int], FrequencyCritic] = {}
        self.critic_optimizers: dict[tuple[int, int], torch.optim.Optimizer] = {}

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
                str(self.cfg.get("dsa_strategy", "color_crop_cutout_flip_scale_rotate")),
                self.generator,
                params=self.official_aug_params,
            )
        if self.diffaug_impl != "local":
            raise ValueError(f"Unknown diffaug_impl: {self.diffaug_impl}")
        params = self.augment.sample(*self.im_size)
        return self.augment.apply(real_images, params), self.augment.apply(
            synthetic_images, params
        )

    def _synthetic_class(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        class_idx: int,
    ) -> torch.Tensor:
        decoded, decoded_labels = self.decoder.decode(
            images[labels == class_idx],
            labels[labels == class_idx],
            int(self.cfg.get("batch_syn_max", 100000)),
        )
        decoded, _ = self.decoder.subsample(
            decoded,
            decoded_labels,
            int(self.cfg.get("batch_syn_max", 100000)),
        )
        return decoded

    def _expanded_artifact(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        data = []
        targets = []
        for class_idx in range(self.num_classes):
            decoded, decoded_labels = self.decoder.decode(
                images[labels == class_idx],
                labels[labels == class_idx],
                bound=-1,
            )
            data.append(decoded)
            targets.append(decoded_labels)
        return torch.cat(data).detach().cpu(), torch.cat(targets).detach().cpu()

    def _critic(self, view, feature_dim: int) -> FrequencyCritic:
        critic = self.critics.get(view)
        if critic is None:
            critic = FrequencyCritic(
                feature_dim, int(self.cfg["critic_hidden_dim"])
            ).to(self.pool.device)
            self.critics[view] = critic
            self.critic_optimizers[view] = torch.optim.Adam(
                critic.parameters(), lr=float(self.cfg["critic_lr"])
            )
        return critic

    def _class_features(
        self,
        net: nn.Module,
        real_images: torch.Tensor,
        synthetic_images: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        real_features = EmbedderPool.forward_embed(net, real_images).detach()
        synthetic_features = EmbedderPool.forward_embed(net, synthetic_images)
        return real_features, synthetic_features

    def _discrepancy(
        self,
        critic: FrequencyCritic,
        real_features: torch.Tensor,
        synthetic_features: torch.Tensor,
    ) -> torch.Tensor:
        frequencies = critic(
            int(self.cfg["num_frequencies"]),
            self.generator,
            self.pool.device,
        )
        return _ncfd(
            real_features,
            synthetic_features,
            frequencies,
            float(self.cfg["amplitude_weight"]),
            float(self.cfg["phase_weight"]),
        ) * float(self.cfg.get("loss_scale", 300.0))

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
        optimizer_name = str(self.cfg.get("image_optimizer", "sgd")).lower()
        if optimizer_name == "adamw":
            image_optimizer = torch.optim.AdamW(
                [images],
                lr=float(self.dcfg["image_lr"]),
                weight_decay=float(self.cfg.get("image_weight_decay", 0.0)),
            )
        elif optimizer_name == "adam":
            image_optimizer = torch.optim.Adam([images], lr=float(self.dcfg["image_lr"]))
        else:
            image_optimizer = torch.optim.SGD(
                [images],
                lr=float(self.dcfg["image_lr"]),
                momentum=float(self.dcfg["image_momentum"]),
            )
        image_scheduler = None
        if str(self.cfg.get("image_scheduler", "none")).lower() == "reduce_on_plateau":
            image_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                image_optimizer,
                mode="min",
                factor=float(self.cfg.get("image_scheduler_factor", 0.5)),
                patience=int(self.cfg.get("image_scheduler_patience", 500)),
            )
        history = []
        for iteration in range(1, int(self.dcfg["iterations"]) + 1):
            view = self.pool.sample_views(1, self.generator)[0]
            net = self.pool.get(view)
            real_by_class = real_batch_per_class(
                self.dst_train,
                self.num_classes,
                int(self.dcfg["batch_real_per_class"]),
                generator=self.generator,
            )
            first_real = real_by_class[0].to(self.device)
            first_synthetic = self._synthetic_class(images, labels, 0)
            real_features, synthetic_features = self._class_features(
                net, first_real, first_synthetic)
            critic = self._critic(view, real_features.shape[1])
            critic_optimizer = self.critic_optimizers[view]

            critic_losses = []
            for _ in range(int(self.cfg["critic_steps"])):
                critic_optimizer.zero_grad(set_to_none=True)
                total = images.new_zeros(())
                for class_idx in range(self.num_classes):
                    real_images = real_by_class[class_idx].to(self.device)
                    synthetic_images = self._synthetic_class(images, labels, class_idx).detach()
                    real_images, synthetic_images = self._augment_pair(
                        real_images, synthetic_images)
                    real_features, synthetic_features = self._class_features(
                        net, real_images, synthetic_images)
                    total = total + self._discrepancy(
                        critic, real_features, synthetic_features)
                objective = -total / self.num_classes
                objective.backward()
                critic_optimizer.step()
                critic_losses.append(float((-objective).detach()))

            for parameter in critic.parameters():
                parameter.requires_grad_(False)
            image_optimizer.zero_grad(set_to_none=True)
            image_loss = images.new_zeros(())
            for class_idx in range(self.num_classes):
                real_images = real_by_class[class_idx].to(self.device)
                synthetic_images = self._synthetic_class(images, labels, class_idx)
                real_images, synthetic_images = self._augment_pair(
                    real_images, synthetic_images)
                real_features, synthetic_features = self._class_features(
                    net, real_images, synthetic_images)
                image_loss = image_loss + self._discrepancy(
                    critic, real_features, synthetic_features)
            image_loss = image_loss / self.num_classes
            image_loss.backward()
            image_optimizer.step()
            if image_scheduler is not None:
                image_scheduler.step(float(image_loss.detach()))
            for parameter in critic.parameters():
                parameter.requires_grad_(True)

            record = {
                "iter": iteration,
                "loss": float(image_loss.detach()),
                "critic": sum(critic_losses) / len(critic_losses),
                "view": self.pool.view_name(view),
            }
            history.append(record)
            if iteration == 1 or iteration % int(self.dcfg["log_interval"]) == 0:
                print(
                    f"[ncfm {iteration}/{self.dcfg['iterations']}] "
                    f"loss={record['loss']:.4f} critic={record['critic']:.4f}"
                )

        output_images, output_labels = self._expanded_artifact(images, labels)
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


@register_method("ncfm", "distiller")
class NCFM(NCFMDistiller):
    """Registered NCFM entrypoint."""


@register_method("ncfm_noaug", "distiller")
class NCFMNoAug(NCFMDistiller):
    """Registered NCFM-without-augmentation entrypoint (dsa=false config)."""
