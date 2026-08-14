"""Smoke-test CAPM pool architectures.

This script does not train. It checks that each configured network can:
1. build on the requested device,
2. run a forward pass,
3. expose an embedding through embedding_recorder,
4. keep the input-gradient path needed by CAPM distillation.
"""

import argparse
import os
import sys

if os.environ.get("OMP_NUM_THREADS") in ("", "0"):
    os.environ["OMP_NUM_THREADS"] = "1"

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.nets import get_net


DEFAULT_ARCHS = ["ConvNet3", "VGG11", "ResNet18", "MobileNetV2", "ViTTiny", "MLPMixerS"]


def parse_args():
    parser = argparse.ArgumentParser(description="Smoke-test CAPM model interfaces")
    parser.add_argument("--config", default="config/methods/capm_cifar10_ipc10.yaml")
    parser.add_argument("--archs", nargs="+", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--channel", type=int, default=3)
    parser.add_argument("--num-classes", type=int, default=10)
    parser.add_argument("--image-size", type=int, nargs=2, default=[32, 32])
    return parser.parse_args()


def configured_archs(path: str) -> list[str]:
    if not path:
        return list(DEFAULT_ARCHS)
    with open(path, encoding="utf-8") as file:
        cfg = yaml.safe_load(file)
    return list(cfg.get("pool", {}).get("archs", DEFAULT_ARCHS))


def parameter_count(net: torch.nn.Module) -> int:
    return sum(param.numel() for param in net.parameters())


def smoke_one(name: str, args) -> None:
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("requested --device cuda, but CUDA is not visible to PyTorch")

    net = get_net(
        name,
        channel=args.channel,
        num_classes=args.num_classes,
        im_size=tuple(args.image_size),
    ).to(device)
    net.requires_grad_(False)
    net.eval()

    x = torch.randn(
        args.batch_size,
        args.channel,
        *args.image_size,
        device=device,
        requires_grad=True,
    )
    with net.embedding_recorder:
        logits = net(x)
        embedding = net.embedding_recorder.embedding
    embedding.sum().backward()

    expected_logits = (args.batch_size, args.num_classes)
    if tuple(logits.shape) != expected_logits:
        raise RuntimeError(f"{name}: logits shape {tuple(logits.shape)} != {expected_logits}")
    if embedding.shape[0] != args.batch_size:
        raise RuntimeError(f"{name}: embedding batch shape mismatch: {tuple(embedding.shape)}")
    if embedding.shape[1] != net.get_last_layer().in_features:
        raise RuntimeError(
            f"{name}: embedding dim {embedding.shape[1]} != "
            f"last-layer input dim {net.get_last_layer().in_features}"
        )
    if x.grad is None or float(x.grad.abs().sum()) <= 0.0:
        raise RuntimeError(f"{name}: input gradient is missing")

    print(
        f"{name:12s} ok "
        f"params={parameter_count(net) / 1_000_000:.2f}M "
        f"logits={tuple(logits.shape)} "
        f"embedding={tuple(embedding.shape)} "
        f"grad_sum={float(x.grad.abs().sum()):.6e}"
    )


def main():
    args = parse_args()
    archs = args.archs or configured_archs(args.config)
    for arch in archs:
        smoke_one(arch, args)
    print(f"checked {len(archs)} architectures")


if __name__ == "__main__":
    main()
