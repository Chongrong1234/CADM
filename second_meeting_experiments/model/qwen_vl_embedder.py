"""Differentiable adapter for the official Qwen3-VL embedding checkpoint.

The adapter is intentionally lazy: importing the no-augmentation method must
not require the optional Qwen/Transformers stack.  The model is frozen, but
the forward pass is *not* wrapped in ``no_grad`` because synthetic images need
an input gradient.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
from dataclasses import dataclass
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class QwenVLSpec:
    """Immutable provenance and preprocessing settings for a run."""

    model_id: str
    revision: Optional[str]
    instruction: str
    output_dim: int
    max_length: int
    image_min_pixels: int
    image_max_pixels: int


class QwenVLEmbedder:
    """Frozen Qwen3-VL image embedder with a differentiable tensor path.

    The official processor is used once per batch size to construct token and
    image-grid metadata.  Its pixel tensor is then replaced by a differentiable
    resize/normalization/patch view of the input tensor.  This is necessary
    because the processor's normal PIL conversion would sever the synthetic
    image gradient.
    """

    def __init__(
        self,
        model_id: str,
        device: str | torch.device,
        *,
        revision: Optional[str] = None,
        instruction: str = "Represent the user's input.",
        output_dim: int = 4096,
        max_length: int = 8192,
        image_min_pixels: int = 4096,
        image_max_pixels: int = 1843200,
        input_mean: tuple[float, ...] = (0.4914, 0.4822, 0.4465),
        input_std: tuple[float, ...] = (0.2023, 0.1994, 0.2010),
        dtype: torch.dtype = torch.bfloat16,
        model: Any = None,
        processor: Any = None,
        model_path: Optional[str] = None,
    ) -> None:
        self.device = torch.device(device)
        self.model_path = str(model_path or model_id)
        self._injected_backend = model is not None and processor is not None
        self.spec = QwenVLSpec(
            model_id=model_id,
            revision=revision,
            instruction=instruction,
            output_dim=int(output_dim),
            max_length=int(max_length),
            image_min_pixels=int(image_min_pixels),
            image_max_pixels=int(image_max_pixels),
        )
        self._metadata_cache: dict[tuple[int, int, int], dict[str, torch.Tensor]] = {}
        self.input_mean = torch.as_tensor(input_mean, dtype=torch.float32).view(1, 3, 1, 1)
        self.input_std = torch.as_tensor(input_std, dtype=torch.float32).view(1, 3, 1, 1)

        if model is None or processor is None:
            # Qwen3-VL-Embedding is not the generic Qwen3-VL conditional
            # generation model.  The official model repository ships the
            # embedding head in scripts/qwen3_vl_embedding.py, so loading a
            # generic AutoModelForMultimodalLM would silently use the wrong
            # output head.  Formal runs must point at the pinned local copy;
            # this also prevents an accidental network fetch of a moving tag.
            source = Path(model_path or model_id)
            script_path = source / "scripts" / "qwen3_vl_embedding.py"
            if not script_path.is_file():
                raise RuntimeError(
                    "Qwen3-VL-Embedding requires the pinned local model copy "
                    f"with scripts/qwen3_vl_embedding.py; missing {script_path}"
                )
            try:
                spec = spec_from_file_location("cadm_qwen3_vl_embedding", script_path)
                if spec is None or spec.loader is None:
                    raise ImportError(f"cannot load official Qwen script: {script_path}")
                module = module_from_spec(spec)
                spec.loader.exec_module(module)
                model_cls = module.Qwen3VLForEmbedding
                processor_cls = module.Qwen3VLProcessor
            except (ImportError, AttributeError) as exc:  # pragma: no cover
                raise RuntimeError(
                    "Qwen3-VL requires transformers>=4.57 and qwen-vl-utils, "
                    "and the official embedding script must be loadable"
                ) from exc
            kwargs = {"trust_remote_code": True, "torch_dtype": dtype}
            if revision is not None and not source.is_dir():
                kwargs["revision"] = revision
            model = model_cls.from_pretrained(str(source), **kwargs)
            processor = processor_cls.from_pretrained(
                str(source),
                min_pixels=image_min_pixels,
                max_pixels=image_max_pixels,
                padding_side="right",
            )

        self.model = model.to(self.device).eval()
        self.model.requires_grad_(False)
        self.processor = processor

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with open(path, "rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def provenance(self) -> dict[str, Any]:
        """Return a strict, JSON-serializable cache signature.

        Weight shards are represented by name/size/mtime so signature creation
        stays cheap; small configuration and implementation files are hashed.
        """
        source = Path(self.model_path)
        small_files = {}
        weight_files = []
        if source.is_dir():
            for name in (
                "config.json",
                "generation_config.json",
                "preprocessor_config.json",
                "processor_config.json",
                "tokenizer_config.json",
                "model.safetensors.index.json",
                "scripts/qwen3_vl_embedding.py",
            ):
                path = source / name
                if path.is_file():
                    small_files[name] = self._sha256(path)
            for path in sorted(source.glob("*.safetensors")):
                stat = path.stat()
                weight_files.append(
                    {"name": path.name, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
                )
        processor = getattr(self.processor, "image_processor", self.processor)
        versions = {}
        for package in ("torch", "torchvision", "transformers", "qwen-vl-utils"):
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                versions[package] = None
        return {
            "model_id": self.spec.model_id,
            "revision": self.spec.revision,
            "model_source": str(source),
            "small_file_sha256": small_files,
            "weight_files": weight_files,
            "package_versions": versions,
            # The cache target is produced through this adapter's reference
            # path.  Bind it to the exact local adapter implementation so a
            # silently changed preprocessing path cannot reuse old targets.
            "adapter_sha256": self._sha256(Path(__file__).resolve()),
            "image_processor": {
                "patch_size": int(getattr(processor, "patch_size", 16)),
                "temporal_patch_size": int(getattr(processor, "temporal_patch_size", 2)),
                "merge_size": int(getattr(processor, "merge_size", 2)),
                "image_mean": list(getattr(processor, "image_mean", [0.485, 0.456, 0.406])),
                "image_std": list(getattr(processor, "image_std", [0.229, 0.224, 0.225])),
                "min_pixels": self.spec.image_min_pixels,
                "max_pixels": self.spec.image_max_pixels,
            },
            "max_length": self.spec.max_length,
        }

    def _to_pil(self, images: torch.Tensor) -> list[Any]:
        """Restore normalized project tensors to exact uint8-style PIL inputs."""
        try:
            from PIL import Image
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("Pillow is required for Qwen reference preprocessing") from exc
        x = images.detach().cpu().float()
        x = x * self.input_std + self.input_mean
        x = x.clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8)
        return [Image.fromarray(item.permute(1, 2, 0).numpy(), mode="RGB") for item in x]

    def _reference_inputs(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run the released embedding script's exact image preprocessing path."""
        pil_images = self._to_pil(images)
        conversations = [
            [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": self.spec.instruction}],
                },
                {
                    "role": "user",
                    "content": [{
                        "type": "image",
                        "image": image,
                        "min_pixels": self.spec.image_min_pixels,
                        "max_pixels": self.spec.image_max_pixels,
                    }],
                },
            ]
            for image in pil_images
        ]
        text = self.processor.apply_chat_template(
            conversations, add_generation_prompt=True, tokenize=False
        )
        if self._injected_backend:
            # Lightweight contract-test processors intentionally do not depend
            # on qwen-vl-utils.  Production never takes this branch.
            inputs = self.processor(
                text=text,
                images=pil_images,
                padding=True,
                truncation=True,
                max_length=self.spec.max_length,
                do_resize=True,
                min_pixels=self.spec.image_min_pixels,
                max_pixels=self.spec.image_max_pixels,
                return_tensors="pt",
            )
        else:
            try:
                from qwen_vl_utils.vision_process import process_vision_info
            except ImportError as exc:  # pragma: no cover - remote optional stack
                raise RuntimeError(
                    "qwen-vl-utils is required for official Qwen preprocessing"
                ) from exc
            processor_image = getattr(self.processor, "image_processor", self.processor)
            image_patch_size = int(getattr(processor_image, "patch_size", 16))
            processed_images, video_inputs, video_kwargs = process_vision_info(
                conversations,
                image_patch_size=image_patch_size,
                return_video_metadata=True,
                return_video_kwargs=True,
            )
            if video_inputs is not None:
                raise RuntimeError("image-only Qwen preprocessing unexpectedly returned video inputs")
            inputs = self.processor(
                text=text,
                images=processed_images,
                videos=None,
                video_metadata=None,
                padding=True,
                truncation=True,
                max_length=self.spec.max_length,
                do_resize=False,
                return_tensors="pt",
                **video_kwargs,
            )
        return {key: value for key, value in inputs.items()}

    @torch.no_grad()
    def reference_embeddings(self, images: torch.Tensor) -> torch.Tensor:
        """Embed real images through the released non-differentiable path.

        This path is used to build the immutable target cache.  Synthetic image
        optimization uses :meth:`__call__`, whose differentiable pixels must be
        checked against this reference path by the remote smoke gate.
        """
        inputs = self._reference_inputs(images)
        model_inputs = {key: value.to(self.device) for key, value in inputs.items()}
        outputs = self.model(**model_inputs)
        hidden = getattr(outputs, "last_hidden_state", None)
        if hidden is None:
            raise RuntimeError("Qwen model output lacks last_hidden_state")
        embeddings = self._pool_last(hidden, model_inputs["attention_mask"])
        embeddings = F.normalize(embeddings.float(), p=2, dim=-1)
        if embeddings.shape[-1] != self.spec.output_dim:
            raise RuntimeError(
                f"Qwen embedding dimension {embeddings.shape[-1]} != configured "
                f"{self.spec.output_dim}"
            )
        return embeddings

    @staticmethod
    def _pool_last(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        positions = attention_mask.sum(dim=1).to(torch.long) - 1
        rows = torch.arange(hidden.shape[0], device=hidden.device)
        return hidden[rows, positions]

    def _metadata(self, batch_size: int, height: int = 32, width: int = 32) -> dict[str, torch.Tensor]:
        """Build and cache official processor metadata for an image shape."""
        cache_key = (batch_size, height, width)
        cached = self._metadata_cache.get(cache_key)
        if cached is not None:
            return cached
        dummy = torch.zeros(batch_size, 3, height, width, dtype=torch.float32)
        inputs = self._reference_inputs(dummy)
        required = {"input_ids", "attention_mask", "pixel_values", "image_grid_thw"}
        missing = required.difference(inputs)
        if missing:
            raise RuntimeError(f"Qwen processor missing required fields: {sorted(missing)}")
        pixel = inputs["pixel_values"]
        grid = inputs["image_grid_thw"]
        if grid.ndim != 2 or grid.shape[0] != batch_size:
            raise RuntimeError(
                "unexpected Qwen visual metadata shape: "
                f"pixel_values={tuple(pixel.shape)}, image_grid_thw={tuple(grid.shape)}"
            )
        # Qwen3-VL's official processor returns flattened patches with shape
        # [num_patches, 3 * temporal_patch_size * patch_h * patch_w].  The
        # injected fake processor used by the contract tests returns the older
        # four-dimensional [num_patches, 3, patch_h, patch_w] form, so retain
        # support for both representations.
        if pixel.ndim not in (2, 4):
            raise RuntimeError(
                "unexpected Qwen visual metadata rank: "
                f"pixel_values={tuple(pixel.shape)}, image_grid_thw={tuple(grid.shape)}"
            )
        patches_per_image = pixel.shape[0] // batch_size
        if patches_per_image * batch_size != pixel.shape[0]:
            raise RuntimeError("Qwen pixel_values cannot be split by batch")
        processor = getattr(self.processor, "image_processor", self.processor)
        merge_size = int(getattr(processor, "merge_size", 2))
        if pixel.ndim == 4:
            temporal_patch_size = 1
            patch_h, patch_w = int(pixel.shape[-2]), int(pixel.shape[-1])
        else:
            temporal_patch_size = int(getattr(processor, "temporal_patch_size", 2))
            patch_size = int(getattr(processor, "patch_size", 16))
            channels = 3
            flat_spatial = pixel.shape[-1] // (channels * temporal_patch_size)
            if channels * temporal_patch_size * flat_spatial != pixel.shape[-1]:
                raise RuntimeError(
                    "Qwen flattened patch dimension is incompatible with RGB "
                    f"temporal patches: pixel_values={tuple(pixel.shape)}"
                )
            patch_h = patch_w = patch_size
            if patch_h * patch_w != flat_spatial:
                raise RuntimeError(
                    "Qwen flattened patch size does not match processor patch_size: "
                    f"flat_spatial={flat_spatial}, patch_size={patch_size}"
                )
        height = int(grid[0, 1]) * patch_h
        width = int(grid[0, 2]) * patch_w
        if height <= 0 or width <= 0:
            raise RuntimeError("Qwen processor returned invalid visual grid")
        if (height // patch_h) % merge_size or (width // patch_w) % merge_size:
            raise RuntimeError(
                "Qwen visual grid is incompatible with spatial merge: "
                f"grid={height // patch_h}x{width // patch_w}, merge={merge_size}"
            )
        cached = {
            "input_ids": inputs["input_ids"],
            "attention_mask": inputs["attention_mask"],
            "image_grid_thw": grid,
            "pixel_shape": torch.tensor(
                [pixel.ndim, patches_per_image, temporal_patch_size,
                 patch_h, patch_w, height, width, merge_size],
                dtype=torch.long,
            ),
        }
        self._metadata_cache[cache_key] = cached
        return cached

    @torch.no_grad()
    def reference_pixel_values(self, images: torch.Tensor) -> torch.Tensor:
        """Expose official pixels for the remote parity gate only."""
        return self._reference_inputs(images)["pixel_values"].to(self.device)

    @staticmethod
    def _pillow_bicubic_resize_ste(
        images: torch.Tensor,
        output_height: int,
        output_width: int,
    ) -> torch.Tensor:
        """Exactly reproduce Pillow 8-bit BICUBIC forward values with STE gradients.

        ``qwen_vl_utils.fetch_image`` calls Pillow on an RGB image.  Pillow's
        8-bit implementation is not PyTorch bicubic: it trims and renormalizes
        edge taps, quantizes coefficients to 22-bit fixed point, and rounds
        after each separable pass.  The forward branch below mirrors those
        details.  Its continuous counterpart supplies the surrogate gradient
        needed to optimize synthetic pixels.
        """
        if images.ndim != 4:
            raise ValueError("Pillow resize expects [B,C,H,W]")
        precision = 1 << 22

        def cubic_kernel(distance: torch.Tensor) -> torch.Tensor:
            distance = distance.abs()
            a = -0.5
            return torch.where(
                distance < 1.0,
                ((a + 2.0) * distance - (a + 3.0)) * distance.square() + 1.0,
                torch.where(
                    distance < 2.0,
                    (((distance - 5.0) * distance + 8.0) * distance - 4.0) * a,
                    torch.zeros_like(distance),
                ),
            )

        def coefficients(input_size: int, output_size: int):
            # This is Pillow's ``precompute_coeffs`` for an upsample:
            # support=2, scale=input_size/output_size, ksize=5.
            centers = (
                torch.arange(output_size, device=images.device, dtype=torch.float64)
                + 0.5
            ) * (float(input_size) / output_size)
            lower = torch.trunc(centers - 2.0 + 0.5).to(torch.long).clamp_min(0)
            upper = torch.trunc(centers + 2.0 + 0.5).to(torch.long).clamp_max(input_size)
            offsets = torch.arange(5, device=images.device, dtype=torch.long)
            raw_indices = lower[:, None] + offsets
            valid = raw_indices < upper[:, None]
            weights = cubic_kernel(
                (
                    offsets[None, :].to(torch.float64)
                    + lower[:, None].to(torch.float64)
                    - centers[:, None]
                    + 0.5
                )
            ) * valid
            weights = weights / weights.sum(dim=1, keepdim=True)
            fixed = torch.where(
                weights < 0.0,
                torch.ceil(weights * precision - 0.5),
                torch.floor(weights * precision + 0.5),
            )
            return raw_indices.clamp_max(input_size - 1), weights, fixed

        def ste_round_u8(values: torch.Tensor) -> torch.Tensor:
            forward = torch.floor(values + 0.5).clamp(0.0, 255.0)
            return values + (forward - values).detach()

        def horizontal(values: torch.Tensor, indices, weights, fixed) -> torch.Tensor:
            selected = values[:, :, :, indices]
            continuous = (selected * weights[None, None, None, :, :]).sum(dim=-1)
            fixed_sum = (selected * fixed[None, None, None, :, :]).sum(dim=-1)
            forward = torch.floor((fixed_sum + (precision >> 1)) / precision).clamp(0.0, 255.0)
            return continuous + (forward - continuous).detach()

        def vertical(values: torch.Tensor, indices, weights, fixed) -> torch.Tensor:
            selected = values[:, :, indices, :]
            continuous = (selected * weights[None, None, :, :, None]).sum(dim=3)
            fixed_sum = (selected * fixed[None, None, :, :, None]).sum(dim=3)
            forward = torch.floor((fixed_sum + (precision >> 1)) / precision).clamp(0.0, 255.0)
            return continuous + (forward - continuous).detach()

        height_indices, height_weights, height_fixed = coefficients(
            int(images.shape[-2]), output_height
        )
        width_indices, width_weights, width_fixed = coefficients(
            int(images.shape[-1]), output_width
        )
        # ``images`` is RGB [0,1]; source and intermediate PIL canvases are
        # uint8.  The first STE makes the source forward-exact as well.
        source = ste_round_u8(images * 255.0)
        return vertical(
            horizontal(source, width_indices, width_weights, width_fixed),
            height_indices,
            height_weights,
            height_fixed,
        ).to(images.dtype) / 255.0

    def _differentiable_pixels(self, images: torch.Tensor, metadata: dict[str, torch.Tensor]) -> torch.Tensor:
        """Convert normalized CIFAR tensors into the processor's patch tensor."""
        shape = metadata["pixel_shape"].tolist()
        (
            pixel_rank,
            patches_per_image,
            temporal_patch_size,
            patch_h,
            patch_w,
            height,
            width,
            merge_size,
        ) = shape
        x = images.to(self.device)

        def pil_uint8_ste(values: torch.Tensor) -> torch.Tensor:
            """Match PIL's uint8 image boundary while preserving input gradients.

            The released ``process_vision_info`` path receives a PIL RGB image,
            so both its source canvas and the resized canvas are quantized to
            8-bit values.  A literal ``round`` would cut the synthetic-image
            gradient; the straight-through form has the same forward value and
            identity backward derivative.
            """
            if self._injected_backend:
                # Contract-test backends use arbitrary marker values to test
                # patch order and are not modeling a PIL boundary.
                return values
            clipped = values.clamp(0.0, 1.0)
            quantized = torch.round(clipped * 255.0) / 255.0
            return clipped + (quantized - clipped).detach()

        # The project stores CIFAR tensors in dm_official normalized space;
        # Qwen's image processor expects RGB values before its own normalization.
        x = x.float() * self.input_std.to(x.device) + self.input_mean.to(x.device)
        x = pil_uint8_ste(x)
        if self._injected_backend:
            # Keep lightweight marker-value tests independent of Pillow's RGB
            # uint8 boundary.  Production always follows the branch below.
            x = F.interpolate(
                x.float(), size=(height, width), mode="bicubic", align_corners=False
            )
        elif tuple(x.shape[-2:]) == (height, width):
            # Qwen's smart-resize has already chosen the input canvas.  A
            # 64x64 RDED mosaic is therefore passed through unchanged (apart
            # from the real PIL uint8 boundary above); running a nominal
            # 64->64 bicubic resize wastes time and cannot add information.
            # This branch is forward-identical to Pillow's same-size resize
            # and keeps the STE identity gradient.
            pass
        else:
            x = self._pillow_bicubic_resize_ste(x, height, width)
        processor = getattr(self.processor, "image_processor", self.processor)
        mean = getattr(processor, "image_mean", [0.485, 0.456, 0.406])
        std = getattr(processor, "image_std", [0.229, 0.224, 0.225])
        mean_t = torch.as_tensor(mean, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
        std_t = torch.as_tensor(std, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
        x = (x - mean_t) / std_t
        expected = patches_per_image * patch_h * patch_w
        if height * width != expected:
            raise RuntimeError(
                "Qwen visual grid is not rectangular patch-compatible: "
                f"canvas={height}x{width}, expected patches={expected}"
            )
        grid_h, grid_w = height // patch_h, width // patch_w
        # Match the official Qwen image processor exactly: patches are grouped
        # by spatial-merge blocks before flattening, not emitted in ordinary
        # raster order.  The temporal copy sits between channel and spatial
        # patch dimensions in the flattened visual-tower input.
        patches = x.reshape(
            x.shape[0],
            3,
            grid_h // merge_size,
            merge_size,
            patch_h,
            grid_w // merge_size,
            merge_size,
            patch_w,
        ).permute(0, 2, 5, 3, 6, 1, 4, 7)
        if pixel_rank == 4:
            return patches.reshape(
                x.shape[0] * patches_per_image, 3, patch_h, patch_w
            )
        return (
            patches.unsqueeze(6)
            .expand(-1, -1, -1, -1, -1, -1, temporal_patch_size, -1, -1)
            .reshape(
                x.shape[0] * patches_per_image,
                3 * temporal_patch_size * patch_h * patch_w,
            )
        )

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"Qwen images must be [B,3,H,W], got {tuple(images.shape)}")
        metadata = self._metadata(
            int(images.shape[0]), int(images.shape[-2]), int(images.shape[-1])
        )
        inputs = {
            "input_ids": metadata["input_ids"].to(self.device),
            "attention_mask": metadata["attention_mask"].to(self.device),
            "image_grid_thw": metadata["image_grid_thw"].to(self.device),
            "pixel_values": self._differentiable_pixels(images, metadata),
        }
        outputs = self.model(**inputs)
        hidden = getattr(outputs, "last_hidden_state", None)
        if hidden is None:
            raise RuntimeError("Qwen model output lacks last_hidden_state")
        embeddings = self._pool_last(hidden, inputs["attention_mask"])
        embeddings = F.normalize(embeddings.float(), p=2, dim=-1)
        if embeddings.shape[-1] != self.spec.output_dim:
            raise RuntimeError(
                f"Qwen embedding dimension {embeddings.shape[-1]} != "
                f"configured {self.spec.output_dim}"
            )
        return embeddings
