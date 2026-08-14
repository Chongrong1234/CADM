# Cross-Architecture Prototype Matching

当前工程目录是 `capm/`。完整方法设计见 [跨架构原型匹配方案.md](跨架构原型匹配方案.md)。

`capm/` 是当前 CAPM 工程实现：按架构与 checkpoint 建立冻结 embedding 视角池，预计算每类 `IPC` 个 K-means 原型，并以目标架构原型的最近真实样本初始化合成图像。

## 目录

```text
capm/
├── config/methods/               # 对照基线默认配置
├── dataset/                      # 真实数据加载
├── loss/                         # CAPM 与 OT 损失
├── method/                       # CAPM 主方法、CAPM 配方和基线方法
├── model/                        # 网络定义与 checkpoint 视角池
├── registry/                     # 基线方法注册表
├── scripts/                      # 数据准备、训练、蒸馏、评测入口
├── tests/                        # 单元测试和冒烟测试
└── utils/                        # 配置、预计算、训练评测工具
```

## CAPM 运行

```bash
cd capm

python scripts/train_checkpoint_pool.py \
  --config method/capm_cifar10_ipc10.yaml \
  --archs all \
  --device cuda

python scripts/run_capm.py \
  --config method/capm_cifar10_ipc10.yaml \
  --device cuda

python scripts/evaluate_synthetic.py \
  --config method/capm_cifar10_ipc10.yaml \
  --syn checkpoints/distill/CIFAR10_ipc10/syn_final.pt \
  --archs ConvNet3 VGG11 ResNet18 \
  --device cuda
```

## 基线运行

```bash
cd capm
python scripts/run_method.py --method dm --device cuda
```

## 测试

```bash
cd capm
pytest -q tests
```

## 工程原则

1. 只使用真实数据和真实 checkpoint；缺资源或配置错误时直接失败。
2. 可复用模块保持最小实现，优先新增清晰模块，避免改动无关路径。
3. 实验入口保持外部命令可直接调试：CAPM 用 `scripts/run_capm.py`，基线用 `scripts/run_method.py`。
