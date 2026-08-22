"""Official NCFM condensation loop, with augmentation disabled by config.

The implementation follows the public CVPR 2025 NCFM code path:
Gaussian characteristic-function frequencies, class-wise image updates,
calibration updates, AdamW image optimization, and interpolation between
randomly initialized and pretrained ConvNet models.
"""

import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from model.nets import get_net
from registry import register_method

from .base import BaseDistiller
from .common import class_tensor_cache, init_syn_from_real
from .idc import MultiFormation

# _cf_loss 频率矩阵的 (pinned, gpu) 缓冲缓存，键为 (num, dim, dtype, device)。
_FREQUENCY_BUFFER_CACHE: dict = {}


def _frequency_buffers(
    num_frequencies: int, dim: int, dtype: torch.dtype, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """(pinned CPU staging, GPU) 缓冲对，按形状/设备复用。"""
    key = (int(num_frequencies), int(dim), dtype, str(device))
    pair = _FREQUENCY_BUFFER_CACHE.get(key)
    if pair is None:
        pin = torch.empty(int(num_frequencies), int(dim), dtype=dtype).pin_memory()
        gpu = torch.empty(int(num_frequencies), int(dim), dtype=dtype, device=device)
        pair = (pin, gpu)
        _FREQUENCY_BUFFER_CACHE[key] = pair
    return pair


def _cf_loss(
    real_features: torch.Tensor,
    synthetic_features: torch.Tensor,
    num_frequencies: int,
    alpha: float,
    beta: float,
    generator: torch.Generator,
) -> torch.Tensor:
    """Official NCFM characteristic-function loss with Gaussian frequencies."""
    with torch.no_grad():
        real_features = F.normalize(real_features, dim=1)
    synthetic_features = F.normalize(synthetic_features, dim=1)
    # 频率矩阵仍在 CPU 侧用同一 generator 采样（值逐位不变），但经 pinned
    # staging + non_blocking 拷贝上 GPU，省掉 pageable H2D 的同步停顿。
    pin, gpu = _frequency_buffers(
        int(num_frequencies),
        synthetic_features.shape[1],
        synthetic_features.dtype,
        synthetic_features.device,
    )
    torch.randn(
        int(num_frequencies),
        synthetic_features.shape[1],
        generator=generator,
        dtype=synthetic_features.dtype,
        out=pin,
    )
    gpu.copy_(pin, non_blocking=True)
    frequencies = gpu

    real_projection = frequencies @ real_features.T
    synthetic_projection = frequencies @ synthetic_features.T
    real_cos = real_projection.cos().mean(dim=1)
    real_sin = real_projection.sin().mean(dim=1)
    synthetic_cos = synthetic_projection.cos().mean(dim=1)
    synthetic_sin = synthetic_projection.sin().mean(dim=1)
    real_amplitude = torch.sqrt(real_cos.square() + real_sin.square())
    synthetic_amplitude = torch.sqrt(synthetic_cos.square() + synthetic_sin.square())
    amplitude = (real_amplitude - synthetic_amplitude).square()
    phase = 2 * (
        real_amplitude * synthetic_amplitude
        - real_cos * synthetic_cos
        - real_sin * synthetic_sin
    )
    phase = phase.clamp_min(1e-12)
    return torch.sqrt(alpha * amplitude + beta * phase).mean()


class OfficialModelPool:
    """Load the 20 init/trained ConvNet pairs used by official NCFM."""

    def __init__(self, cfg, channel: int, num_classes: int, im_size, device: str):
        pool_cfg = cfg["pool"]
        self.device = torch.device(device)
        self.arch = str(pool_cfg.get("arch", "ConvNet"))
        self.num_models = int(pool_cfg.get("num_models", 20))
        root = Path(pool_cfg["ckpt_dir"]) / cfg["dataset"]
        self.init_states = []
        self.trained_states = []
        for model_id in range(self.num_models):
            init_path = root / f"premodel{model_id}_init.pt"
            trained_path = root / f"premodel{model_id}_trained.pt"
            if not init_path.exists() or not trained_path.exists():
                raise FileNotFoundError(
                    "NCFM model pool is incomplete; run scripts/train_ncfm_pool.py "
                    f"first (missing {init_path} or {trained_path})"
                )
            self.init_states.append(self._read_state(init_path))
            self.trained_states.append(self._read_state(trained_path))

        self.interval = get_net(self.arch, channel, num_classes, im_size).to(self.device)
        self.final = get_net(self.arch, channel, num_classes, im_size).to(self.device)
        self.interval.requires_grad_(False)
        self.final.requires_grad_(False)
        self.interval.train()
        self.final.train()
        # 20 对 init/trained 状态总量仅 ~MB 级，整体预搬 GPU；
        # 否则 sample() 每 iter 逐参数 H2D 拷贝是主要停顿源。数值不变。
        self.init_states = [self._move_state(state) for state in self.init_states]
        self.trained_states = [self._move_state(state) for state in self.trained_states]

    def _move_state(self, state):
        return {name: value.to(self.device) for name, value in state.items()}

    @staticmethod
    def _read_state(path: Path):
        data = torch.load(path, map_location="cpu", weights_only=True)
        return data["state_dict"] if "state_dict" in data else data

    @staticmethod
    def _copy_state(model: nn.Module, state) -> None:
        model.load_state_dict(state, strict=True)

    def sample(self, generator: torch.Generator) -> nn.Module:
        model_id = int(torch.randint(self.num_models, (), generator=generator))
        init_state = self.init_states[model_id]
        trained_state = self.trained_states[model_id]
        self._copy_state(self.final, trained_state)
        interpolation = float(torch.rand((), generator=generator))
        with torch.no_grad():
            for name, parameter in self.interval.named_parameters():
                parameter.copy_(
                    interpolation * init_state[name]
                    + (1.0 - interpolation) * trained_state[name]
                )
            for name, buffer in self.interval.named_buffers():
                buffer.copy_(trained_state[name])
        return self.interval


class NCFMDistiller(BaseDistiller):
    """NCFM with no data augmentation and the official optimization schedule."""

    def __init__(self, args, dst_train, dst_test, device):
        super().__init__(args, dst_train, dst_test, device)
        if bool(self.cfg.get("dsa", False)):
            raise ValueError("Strict NCFM no-augmentation mode requires dsa=false")
        info = self.cfg["dataset_info"]
        self.channel = int(info["channel"])
        self.num_classes = int(info["num_classes"])
        self.im_size = tuple(info["im_size"])
        self.ipc = int(self.cfg["ipc"])
        self.dcfg = self.cfg["distill"]
        self.ecfg = self.cfg["eval"]
        self.generator = torch.Generator().manual_seed(int(self.cfg.get("seed", 0)))
        self.decoder = MultiFormation(
            int(self.cfg.get("factor", 2)),
            str(self.cfg.get("decode_type", "single")),
            self.im_size,
            float(self.cfg.get("decoder_pad_value", 0.0)),
            self.generator,
        )
        self.pool = OfficialModelPool(
            self.cfg, self.channel, self.num_classes, self.im_size, device
        )
        self.num_frequencies = int(self.cfg.get("num_frequencies", 4096))
        self.loss_scale = float(self.cfg.get("loss_scale", 300.0))
        self.alpha = float(self.cfg.get("amplitude_weight", 0.5))
        self.beta = float(self.cfg.get("phase_weight", 0.5))
        self.class_data = self._load_class_data()
        self.class_permutations = [None] * self.num_classes
        self.class_positions = [0] * self.num_classes
        mean = torch.as_tensor(info.get("mean", [0.0] * self.channel), device=device)
        std = torch.as_tensor(info.get("std", [1.0] * self.channel), device=device)
        self.lower_bound = ((0.0 - mean) / std).view(1, -1, 1, 1)
        self.upper_bound = ((1.0 - mean) / std).view(1, -1, 1, 1)
        self.np_reg = None
        if self.cfg.get("np"):
            raise ValueError("NP regularization is not part of strict NCFM reruns")

    def _load_class_data(self):
        # 类别张量常驻 GPU（CIFAR10 全量仅 ~600MB），批采样在 GPU 完成，
        # 省掉每 class×iter 的整批 H2D；采样值与 CPU 路径逐位一致。
        return class_tensor_cache(self.dst_train, self.num_classes, device=self.device)

    def _real_batches(self):
        batch_size = int(self.dcfg["batch_real_per_class"])
        batches = []
        for class_idx, images in enumerate(self.class_data):
            selected = []
            while sum(item.shape[0] for item in selected) < batch_size:
                permutation = self.class_permutations[class_idx]
                position = self.class_positions[class_idx]
                if permutation is None or position >= permutation.numel():
                    permutation = torch.randperm(images.shape[0], generator=self.generator)
                    position = 0
                take = min(batch_size - sum(item.shape[0] for item in selected), permutation.numel() - position)
                take_idx = permutation[position:position + take]
                if images.device.type != "cpu":
                    take_idx = take_idx.to(images.device, non_blocking=True)
                selected.append(images.index_select(0, take_idx))
                position += take
                self.class_permutations[class_idx] = permutation
                self.class_positions[class_idx] = position
            batches.append(torch.cat(selected, dim=0).to(self.device))
        return batches

    def _synthetic_class(self, images, labels, class_idx: int):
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

    @staticmethod
    def _features(net: nn.Module, images: torch.Tensor) -> torch.Tensor:
        with net.embedding_recorder:
            net(images)
            return net.embedding_recorder.embedding

    def _match_loss(self, net, real_images, synthetic_images):
        with torch.no_grad():
            real_features = self._features(net, real_images)
        synthetic_features = self._features(net, synthetic_images)
        return self.loss_scale * _cf_loss(
            real_features,
            synthetic_features,
            self.num_frequencies,
            self.alpha,
            self.beta,
            self.generator,
        )

    def _expanded_artifact(self, images, labels):
        all_images = []
        all_labels = []
        for class_idx in range(self.num_classes):
            decoded, decoded_labels = self.decoder.decode(
                images[labels == class_idx], labels[labels == class_idx], bound=-1
            )
            all_images.append(decoded)
            all_labels.append(decoded_labels)
        return torch.cat(all_images).detach().cpu(), torch.cat(all_labels).detach().cpu()

    def _clamp_images(self, images):
        with torch.no_grad():
            images.copy_(torch.maximum(torch.minimum(images, self.upper_bound), self.lower_bound))

    def distill(self):
        images, labels = init_syn_from_real(
            self.dst_train,
            self.num_classes,
            self.ipc,
            self.channel,
            self.im_size,
            generator=self.generator,
            init="mix",
            factor=int(self.cfg.get("factor", 2)),
        )
        images = nn.Parameter(images.to(self.device))
        labels = labels.to(self.device)
        optimizer = torch.optim.AdamW(
            [images],
            lr=float(self.dcfg.get("image_lr", 0.001)),
            weight_decay=float(
                self.cfg.get("image_weight_decay", self.dcfg.get("image_weight_decay", 5e-4))
            ),
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(
                self.cfg.get("image_scheduler_factor", self.dcfg.get("image_scheduler_factor", 0.5))
            ),
            patience=int(
                self.cfg.get("image_scheduler_patience", self.dcfg.get("image_scheduler_patience", 500))
            ),
        )
        history = []
        for iteration in range(1, int(self.dcfg["iterations"]) + 1):
            self._clamp_images(images)
            net = self.pool.sample(self.generator)
            real_by_class = self._real_batches()
            # device 侧 float64 累加（fp32→fp64 精确、顺序不变），逐 class 的
            # float() 同步降为每 iter 一次（stack 后单次 D2H）。
            match_acc = torch.zeros((), dtype=torch.float64, device=self.device)
            for class_idx in range(self.num_classes):
                synthetic = self._synthetic_class(images, labels, class_idx)
                loss = self._match_loss(net, real_by_class[class_idx], synthetic)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                match_acc += loss.detach()

            calibration_acc = torch.zeros((), dtype=torch.float64, device=self.device)
            for class_idx in range(self.num_classes):
                synthetic = self._synthetic_class(images, labels, class_idx)
                targets = torch.full(
                    (synthetic.shape[0],), class_idx, dtype=torch.long, device=self.device
                )
                loss = F.cross_entropy(self.pool.final(synthetic), targets)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                calibration_acc += loss.detach()

            match_sum, calibration_sum = torch.stack([match_acc, calibration_acc]).cpu().tolist()
            current_loss = (match_sum + calibration_sum) / self.num_classes
            scheduler.step(current_loss)
            record = {
                "iter": iteration,
                "match_loss": match_sum / self.num_classes,
                "calibration_loss": calibration_sum / self.num_classes,
                "loss": current_loss,
                "lr": optimizer.param_groups[0]["lr"],
            }
            history.append(record)
            if iteration == 1 or iteration % int(self.dcfg["log_interval"]) == 0:
                print(
                    f"[ncfm_noaug {iteration}/{self.dcfg['iterations']}] "
                    f"match={record['match_loss']:.4f} "
                    f"calib={record['calibration_loss']:.4f} "
                    f"lr={record['lr']:.6g}"
                )

        output_images, output_labels = self._expanded_artifact(images, labels)
        with open(self.out_dir / "history.json", "w", encoding="utf-8") as file:
            json.dump(history, file, ensure_ascii=False, indent=1)
        return {
            "images": output_images,
            "labels": output_labels,
            "info": {
                "final_loss": history[-1]["loss"],
                "final_match_loss": history[-1]["match_loss"],
                "final_calibration_loss": history[-1]["calibration_loss"],
                "iterations": int(self.dcfg["iterations"]),
                "stored_ipc": self.ipc,
                "expanded_samples": int(output_images.shape[0]),
                "augmentation": "none",
                "official_model_pool": int(self.pool.num_models),
            },
        }


@register_method("ncfm", "distiller")
class NCFM(NCFMDistiller):
    """Strict NCFM entrypoint; configuration must disable augmentation."""


@register_method("ncfm_noaug", "distiller")
class NCFMNoAug(NCFMDistiller):
    """Compatibility name for the strict no-augmentation NCFM rerun."""
