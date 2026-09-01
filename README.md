# Cross-Architecture Prototype Matching

当前工程目录是 `capm/`。完整方法设计见 [跨架构原型匹配方案.md](跨架构原型匹配方案.md)。

`capm/` 是当前 CAPM 工程实现：按架构与 checkpoint 建立冻结 embedding 视角池，预计算每类 `IPC` 个 K-means 原型，并以目标架构原型的最近真实样本初始化合成图像。

## 目录

```text
capm/
├── config/methods/               # CAPM 配方和基线方法配置
├── dataset/                      # 真实数据加载
├── loss/                         # CAPM 与 OT 损失
├── method/                       # CAPM 主方法和基线方法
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
  --config config/methods/capm_cifar10_ipc10.yaml \
  --archs all \
  --device cuda

python scripts/run_capm.py \
  --config config/methods/capm_cifar10_ipc10.yaml \
  --device cuda

python scripts/evaluate_synthetic.py \
  --config config/methods/capm_cifar10_ipc10.yaml \
  --syn checkpoints/distill/CIFAR10_ipc10/syn_final.pt \
  --archs ConvNet3 VGG11 ResNet18 \
  --device cuda
```

当前 CIFAR-10 配方（checkpoint 池 + CAPM 蒸馏 + 评测）：

```bash
cd capm

python scripts/train_checkpoint_pool.py \
  --config config/methods/capm_cifar10_ipc10.yaml \
  --archs all \
  --device cuda

python -m torch.distributed.run \
  --nproc_per_node=2 \
  --master_addr=127.0.0.1 \
  --master_port=29571 \
  scripts/run_capm.py \
  --config config/methods/capm_cifar10_ipc10.yaml \
  --device cuda \
  --amp \
  --distributed

python scripts/evaluate_synthetic.py \
  --config config/methods/capm_cifar10_ipc10.yaml \
  --syn <distill 产物 syn_final.pt 路径> \
  --archs ConvNet3IN \
  --device cuda
```

产物、日志和缓存默认写到 `/root/autodl-tmp/CADM_checkpoints`、
`/root/autodl-tmp/CADM_logs`，避免占用系统盘。

快速本地调试只跑 10 次蒸馏，并画 loss 曲线：

```bash
cd capm

python scripts/run_capm.py \
  --config config/methods/capm_debug_cifar10.yaml \
  --run-name debug_single_fp32 \
  --device cpu

python scripts/plot_loss_curve.py \
  --history test_runs/capm_debug/distill/debug_single_fp32/history.json \
  --out test_runs/capm_debug/distill/debug_single_fp32/loss_curve.png

rm -rf test_runs/
```

CUDA 混合精度：

```bash
python scripts/run_capm.py \
  --config config/methods/capm_cifar10_ipc10.yaml \
  --device cuda \
  --amp
```

DDP 需要至少 2 个进程；CUDA 多卡时默认用 NCCL，CPU 调试时显式用 gloo：

```bash
python -m torch.distributed.run \
  --nproc_per_node=2 \
  --master_addr=127.0.0.1 \
  --master_port=29571 \
  scripts/run_capm.py \
  --config config/methods/capm_cifar10_ipc10.yaml \
  --device cuda \
  --amp \
  --distributed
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
pytest -q tests/test_capm.py
python scripts/smoke_capm_models.py --config config/methods/capm_cifar10_ipc10.yaml --device cpu
```

## 工程原则

1. 只使用真实数据和真实 checkpoint；缺资源或配置错误时直接失败。
2. 可复用模块保持最小实现，优先新增清晰模块，避免改动无关路径。
3. 实验入口保持外部命令可直接调试：CAPM 用 `scripts/run_capm.py`，基线用 `scripts/run_method.py`。
