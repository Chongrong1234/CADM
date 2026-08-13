"""6 架构（自有 4 个 + DeepCore 的 VGG11/ResNet18）的前向与 embedding 接口测试。"""

import pytest
import torch

from model.nets import get_net

ARCHS = ["ConvNet3", "VGG11", "ResNet18", "MobileNetV2", "ViTTiny", "MLPMixerS"]


@pytest.mark.parametrize("name", ARCHS)
def test_forward_shape_and_embedding_dim(name):
    """32×32 假输入：logits 形状正确，embedding 维度与 get_last_layer().in_features 一致。"""
    net = get_net(name, channel=3, num_classes=10, im_size=(32, 32))
    net.eval()
    x = torch.randn(4, 3, 32, 32)
    with net.embedding_recorder:
        out = net(x)
        emb = net.embedding_recorder.embedding
    assert out.shape == (4, 10)
    assert emb.shape[0] == 4
    assert emb.shape[1] == net.get_last_layer().in_features


@pytest.mark.parametrize("name", ARCHS)
def test_input_grad_path(name):
    """冻结参数后，embedding 对输入仍有梯度（蒸馏依赖 ∇_S，严禁 no_grad 包裹前向）。"""
    net = get_net(name, channel=3, num_classes=10, im_size=(32, 32))
    net.requires_grad_(False)
    net.eval()
    x = torch.randn(2, 3, 32, 32, requires_grad=True)
    with net.embedding_recorder:
        net(x)
        emb = net.embedding_recorder.embedding
    emb.sum().backward()
    assert x.grad is not None
    assert x.grad.abs().sum() > 0
