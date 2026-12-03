"""Image-file boundary shared by RDED synthesis and paper evaluation."""

from __future__ import annotations

import io

import numpy as np
import torch
from PIL import Image


def jpeg_roundtrip(image: torch.Tensor) -> torch.Tensor:
    """Mirror RDED's ``astype(uint8) -> PIL.save(.jpg) -> ImageFolder`` path."""
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError("RDED JPEG input must be [3,H,W]")
    array = (
        image.detach()
        .clamp(0.0, 1.0)
        .mul(255.0)
        .permute(1, 2, 0)
        .cpu()
        .numpy()
        .astype(np.uint8)
    )
    buffer = io.BytesIO()
    # Pillow's defaults (including JPEG quality=75) are deliberately kept:
    # the released RDED save_images function also passes no JPEG options.
    Image.fromarray(array, mode="RGB").save(buffer, format="JPEG")
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        decoded_array = np.asarray(decoded.convert("RGB"), dtype=np.uint8).copy()
    return torch.from_numpy(decoded_array).permute(2, 0, 1).float().div_(255.0)


__all__ = ["jpeg_roundtrip"]
