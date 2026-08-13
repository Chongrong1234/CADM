# CADM：跨架构分布匹配（Cross-Architecture Distribution Matching）数据集蒸馏

用 **6 种代表性架构 × 3 个学习阶段**（early/mid/late = 训练 schedule 的 10%/50%/100% 快照）构造 18 个冻结嵌入空间，在传统分布匹配（L_match，逐 embedder 类均值匹配）之外新增**一个**跨架构损失 L_cadm：让合成数据在每个空间的关系结构（类均值 cosine Gram，C×C，维度无关）复现真实数据的**跨架构共识结构** Ḡ_s(T)。方法设计见 `/root/CADM/CADM_方案_简洁版.md`。

基建复用 [DeepCore](/root/DeepCore)（网络模板、数据集包装、顶层 `utils.py` 训练循环），**不修改 DeepCore 任何文件**。

## 工程架构

工程采用 ImageBindDC 风格的**单层实现结构**：CADM 不是一个单独的子工程，也不保留
`cadm/cadm/` 形式的内层算法包。CADM、DM、CAFE、DC、MTT 和 coreset 基线全部在同一套
`model/`、`loss/`、`method/`、`dataset/`、`utils/` 目录下实现，并通过同一个注册表和入口运行。

这样做的目的很直接：

- 方法之间共享网络、损失、数据加载、产物格式和配置约束。
- 替换或精确复现某个基线时，只改对应的 `method/` 与 `loss/` 文件，不改训练入口。
- CADM 的 embedder 池、真实目标预计算和跨架构损失是普通工程组件，不形成第二套框架。
- 所有方法统一产出 `artifact.pt` 和 `meta.json`，方便评测、对比和批量实验。

### 目录职责

```text
cadm/
├── pipeline.py                  # ImageBindDC 风格主入口
├── pipeline_noise.py            # 对统一入口追加图像裁剪范围的变体
├── requirements.txt
│
├── base/                        # BaseDataset、BaseLoss 等最小抽象
├── registry/                    # 唯一注册中心：MODEL / DATASET / LOSS / METHOD
├── factory/                     # 按注册名创建对象的薄工厂
│
├── config/                      # 唯一配置目录
│   ├── methods/                 # 每种方法的严格默认 YAML
│   ├── recipes/                 # 可直接执行的端到端实验配方
│   └── experiments/             # pipeline 默认配置与冒烟实验矩阵
│
├── dataset/
│   ├── data.py                  # 真实数据加载、名称别名、FakeData 调试数据
│   └── cadm_dataset.py          # DATASET registry builder
│
├── model/
│   ├── builder.py               # MODEL registry builder 与 get_model()
│   ├── embedder_pool.py         # CADM 的冻结 6 架构 x 3 阶段 embedder 池
│   └── nets/                    # ConvNet3、MobileNetV2、ViTTiny、MLPMixerS
│                                # 未命中时回落到 deepcore.nets
│
├── loss/
│   ├── cadm.py                  # class_means、cosine_gram、L_match、L_cadm
│   ├── matching.py              # mean/cov/Gram/MMD/SW/energy 等共享匹配项
│   └── cf.py                    # Characteristic Function discrepancy
│
├── method/
│   ├── base.py                  # BaseMethod、BaseDistiller、BaseSelector 与标准产物
│   ├── cadm.py                  # CADMMethod、CADMDistiller
│   ├── dm_family/               # DM、CAFE、DataDAM、IDM、M3D 等
│   ├── optimization_family.py   # DC、DSA、IDC、DREAM、DCC、DSAC
│   ├── trajectory_family.py     # MTT、ATT、FTD、TESLA
│   └── coreset_baselines.py     # random、herding、kcenter
│
├── utils/
│   ├── config.py                # 默认配置加载、严格合并、--override 校验
│   ├── precompute.py            # CADM 真实集目标 μ(T)、G(T)、Gbar(T) 的缓存预计算
│   ├── evaluate.py              # 合成数据评测，复用 DeepCore SGD 训练循环
│   └── setup_exp.py             # pipeline 配置辅助入口
│
├── scripts/
│   ├── run_method.py            # 所有方法的统一运行入口
│   ├── train_embedders.py       # 训练 CADM embedder snapshots
│   ├── run_distill.py           # CADM 直接蒸馏入口
│   ├── run_eval.py              # 合成数据评测入口
│   ├── check_datasets.py        # 检查数据目录
│   ├── prepare_datasets.py      # 准备本地数据集
│   └── smoke/                   # 可从任意工作目录执行的 shell 冒烟命令
│
└── tests/                       # CPU pytest：注册、网络、损失、数据与端到端冒烟
```

### 依赖方向

依赖始终由上层工作流指向底层组件，底层不会反向依赖具体方法：

```text
pipeline.py / scripts/run_method.py
            |
            v
  utils.config + dataset + registry + factory
            |
            v
       method/<method>.py
       |       |       |
       v       v       v
    model/   loss/   utils/
       |               |
       +-------> DeepCore <------- dataset/
```

- `registry/register.py` 是唯一的注册中心。`METHOD` 保存全部 CADM 与基线方法；
  `MODEL`、`DATASET`、`LOSS` 保存对应组件。
- `method/__init__.py` 自动导入 `method/` 下的实现文件，触发
  `@register_method(name, kind)` 注册。新增方法不需要修改入口脚本。
- `factory/factory.py` 只通过注册名创建对象。`pipeline.py` 不依赖任何具体方法类。
- `model/` 和 `loss/` 只提供可复用能力，不依赖 `method/` 中的某一篇论文实现。
- `utils/` 提供配置、预计算和评测等工作流能力；它们不注册方法，也不持有方法分支逻辑。
- [DeepCore](/root/DeepCore) 只作为只读依赖：复用其部分网络、数据集和训练/测试循环，
  本工程不修改 DeepCore 文件。

### 统一运行链

所有方法经 `pipeline.py` 或 `scripts/run_method.py` 使用相同链路：

```text
method 配置 YAML
  -> utils.config.load_method_config()
  -> dataset.CADMDatasetBuilder
  -> registry.get_method(method_name)
  -> Method(cfg, dst_train, dst_test, device)
  -> BaseMethod.run()
  -> results/{method}/{dataset}_ipc{ipc}_seed{seed}/
       ├── artifact.pt
       └── meta.json
```

`BaseDistiller` 方法的 `artifact.pt` 固定包含 `images` 和 `labels`；
`BaseSelector` 方法固定包含 `indices`。`meta.json` 记录方法名、配置快照、耗时和最终指标。
因此 CADM 和所有基线的下游读取方式一致。

### 配置约定

工程只保留 `config/`，不再同时维护 `config/` 与 `configs/`：

- `config/methods/{method}.yaml`：统一方法入口的默认配置。`utils.config.load_method_config()`
  加载后允许通过 `--config` 严格合并和 `--override key=value` 单项覆盖。
- `config/recipes/*.yaml`：端到端实验配方。当前
  `config/recipes/cadm_cifar10_ipc10.yaml` 同时包含 embedder 训练、CADM 蒸馏和评测所需字段，
  由 `train_embedders.py`、`run_distill.py`、`run_eval.py` 共用。
- `config/experiments/default.yaml`：`pipeline.py` 的默认实验入口配置。
- `config/experiments/smoke.yaml`：CPU/FakeData 的轻量实验矩阵。

方法默认配置和实验配方的职责不同：前者描述“某种方法如何运行”，后者描述“某个完整实验如何复现”。
不要再新增并列的配置目录。

### CADM 在统一架构中的位置

CADM 仅由四个通用目录协作完成：

```text
method/cadm.py
  -> model/embedder_pool.py
  -> utils/precompute.py
  -> loss/cadm.py
```

1. `CADMMethod` 从配置装配 `EmbedderPool`。
2. `EmbedderPool` 从 `model/nets/` 或 `deepcore.nets` 创建网络，加载 early/mid/late checkpoint，
   冻结参数但保持对合成图像的输入梯度。
3. `precompute_targets()` 在真实训练集上计算并缓存每个 embedder 的类均值 `μ(T)`、
   关系矩阵 `G(T)` 和阶段共识目标 `Gbar(T)`。
4. `CADMDistiller` 每步从池中采样阶段和架构，使用 `loss/cadm.py` 的
   `L_match + lambda_cadm * L_cadm` 更新合成图像。

CADM 的特殊算法逻辑只存在于上述文件；网络、损失原语、配置系统、产物协议和运行入口与基线共用。

### 基线在统一架构中的位置

- 分布匹配基线共享 `method/dm_family/generic.py` 的优化骨架，差异由注册类声明的损失组合决定。
- 优化类和轨迹类基线分别放在 `optimization_family.py` 与 `trajectory_family.py`，但仍继承同一
  `BaseDistiller` 并输出同一种 artifact。
- Coreset 方法继承 `BaseSelector`，与合成数据方法的区别仅是 artifact 中保存 `indices`。
- 通用均值匹配、协方差、MMD、Gram、CF 等均在 `loss/`，可被 CADM 或任意基线复用。

### 新增或替换方法

新增方法时，不要创建新的顶层算法包，也不要改 `pipeline.py`：

1. 在 `method/` 或合适的子目录新建实现，继承 `BaseDistiller` 或 `BaseSelector`。
2. 为类添加 `@register_method("name", "distiller")` 或 `@register_method("name", "selector")`。
3. 在 `config/methods/name.yaml` 添加默认配置；配置键会被 `utils/config.py` 严格校验。
4. 需要新的共享数学项时添加到 `loss/`；需要新的网络时添加到 `model/nets/`。
5. 为注册、数值性质或最小冒烟补充 `tests/`。

已有论文方法如果需要从工程基线替换为精确复现，只改它自己的 `method/` 实现和必要的 `loss/`
组件，配置名、脚本入口、结果目录和评测流程保持不变。

## 环境准备

```bash
pip install -r requirements.txt
pip install -e /root/DeepCore        # deepcore 以本地源码安装（已安装可跳过）
```

要求：Python ≥ 3.10，torch / torchvision（CPU 版可跑测试与冒烟；真实实验建议 GPU）。DeepCore 顶层 `utils.py` 经 `paths.deepcore`（默认 `/root/DeepCore`）以 `sys.path` 方式只读复用。

## 数据集准备

所有方法默认从 `/root/autodl-tmp` 读取数据。下面命令会复用
`/root/autodl-pub` 中已有的 CIFAR 压缩包，并下载缺失的 SVHN、TinyImageNet、
MNIST：

```bash
python scripts/prepare_datasets.py
python scripts/check_datasets.py
```

TinyImageNet 保留官方的 `train/` 与 `val/` 结构；评测集标签直接由
`val/val_annotations.txt` 读取，不依赖无标签的官方 `test/images/` 目录。

## 测试与冒烟（本机 CPU 已通过）

```bash
cd /root/CADM/cadm
python -m pytest tests -v        # 网络形状/接口、损失数值性质、端到端冒烟
python -m pytest tests/test_smoke.py -s   # 冒烟并打印 5 步 loss
```

已注册方法：

- Coreset：`random`, `herding`, `kcenter`
- 优化：`dc`, `dsa`, `idc`, `dream`, `dcc`, `dsac`
- 轨迹匹配：`mtt`, `att`, `ftd`, `tesla`
- 分布匹配：`dm`, `cafe`, `cafe_dsa`（别名 `CAFE+DSA`）, `datadam`, `idm`, `m3d`, `dance`, `dsdm`, `ncfm`, `iid`, `wmdd`, `optical`
- 主方法：`cadm`

统一入口示例：

```bash
python pipeline.py --method dm --synthetic-dataset \
  --override ipc=1 --override distill.iterations=1 --override model=MLP

python pipeline.py --method CAFE+DSA \
  --override ipc=10 --override distill.iterations=3000

python scripts/run_method.py --method dm --synthetic-dataset \
  --override ipc=1 --override distill.iterations=1 --override model=MLP

python scripts/run_method.py --method CAFE+DSA \
  --override ipc=10 --override distill.iterations=3000
```

## 完整实验序列（GPU 机器）

```bash
cd /root/CADM/cadm

# 1. 训练 embedder 池：6 架构在真实 CIFAR-10 上训练 200 epochs，
#    在 10%/50%/100% epoch 处存 snapshots 到 checkpoints/embedders/CIFAR10/{arch}_{early|mid|late}.pt
python scripts/train_embedders.py --config config/recipes/cadm_cifar10_ipc10.yaml --archs all
#    可加 --epochs 400 覆盖；--archs ConvNet3 ViTTiny 只训部分架构

# 2. 蒸馏：装配冻结池 → 预计算 T 侧常量（带缓存）→ 3000 步 Adam 优化 S，
#    产物在 checkpoints/distill/CIFAR10_ipc10/（syn_iter*.pt / syn_final.pt / history.json）
python scripts/run_distill.py --config config/recipes/cadm_cifar10_ipc10.yaml
#    调试可加 --allow-random（ckpt 缺失时用随机权重）

# 3. 评测：在合成数据上按 DeepCore SGD 配方训练评测架构，在真实测试集测 top1，
#    结果打印并写 logs/eval_CIFAR10_syn_final.json
python scripts/run_eval.py --config config/recipes/cadm_cifar10_ipc10.yaml \
    --syn checkpoints/distill/CIFAR10_ipc10/syn_final.pt \
    --archs ConvNet3 VGG11 ResNet18 --epochs 200
```

CIFAR-10 会由 torchvision 自动下载到 `data_path`（需网络；可提前手动放置数据集文件）。换 CIFAR-100 只需改 config 的 `dataset: CIFAR100`。

## 配置项说明（config/recipes/cadm_cifar10_ipc10.yaml）

| 键 | 含义 |
|---|---|
| `dataset` / `data_path` | 数据集名（`deepcore.datasets` 中的函数名）与数据根目录 |
| `seed` | 全局随机种子（S 初始化、每步采样、网络初始化） |
| `ipc` | 每类合成图像数；S 形状 [num_classes×ipc, C, 32, 32] |
| `lambda_cadm` | λ，L_cadm 权重（方法唯一超参，默认 1.0） |
| `pool.archs` | embedder 架构名单（自有注册表 + `deepcore.nets` 任意架构名） |
| `pool.stage_ratios` | early/mid/late 快照在训练 schedule 中的位置 [0.1, 0.5, 1.0] |
| `pool.M` | 每步无放回采样架构数（先抽阶段 s~Uniform{0,1,2}，再抽 M 个架构，只前向这 M 个） |
| `pool.ckpt_dir` | embedder snapshots 根目录，按 `{ckpt_dir}/{dataset}/{arch}_{stage}.pt` 组织 |
| `distill.iterations` / `image_lr` | T_outer 步数 / S 的 Adam 学习率 |
| `distill.log_interval` / `save_interval` | 日志（loss 分量、pairwise/anchor 分解、梯度冲突 cosθ）与中间存档间隔 |
| `embedder_train.*` / `eval.*` | DeepCore SGD 配方：SGD(lr=0.1, momentum=0.9, wd=5e-4, nesterov) + CosineAnnealingLR(eta_min=min_lr) |
| `precompute.batch_size` / `cache_path` | T 侧常量前向批大小 / 缓存路径（键含 dataset 与池配置 sha1，重训 embedder 后自动失效重算） |
| `paths.deepcore` | DeepCore 源码根（复用其顶层 `utils.py` 的 train/test 循环） |
| `paths.checkpoint_dir` / `paths.log_dir` | 存档根目录 / 评测结果 json 目录 |

## 方法实现要点（与历史 bug 对照）

- embedder 参数全部 `requires_grad_(False)` + `eval()`，但 **S 的前向绝不用 `torch.no_grad()` 包裹**（参数冻结 ≠ 切断输入梯度）；仅 T 侧预计算用 `no_grad`（常量）。
- 关系矩阵 `G = cosine_gram(center(μ))`：center 减跨类全局均值，归一化含 eps 保护；C×C 与嵌入维度无关。
- 总损失 `L = L_match + λ·L_cadm`，每步只前向 `sample_step()` 采出的 M 个 embedder。
- 日志免费输出分解诊断：`L_cadm = pairwise + anchor`（方差恒等式，有数值测试保障），以及 ∇L_match 与 ∇λL_cadm 的梯度夹角 cosθ。

## 已知限制

- 本机无 GPU，未跑真实规模实验（200 epochs × 6 架构训练、3000 步蒸馏、评测均未实际执行）；仅完成 CPU 单元测试与 5 步冒烟。
- 本机网络不可用，测试全部使用 `torchvision.datasets.FakeData` / 纯 tensor 假数据；真实实验需自行准备数据集（torchvision 自动下载或手动放置）。
- 随机权重 embedder（`--allow-random` 或 ckpt=None）仅供调试，无方法学意义。
- 池成员数 < M 时 `sample_step` 自动降为无放回抽全部成员（冒烟测试用 M=2）。
- 蒸馏时 embedder 处于 eval 模式（BN 用 running stats）；随机初始化的 BN 网络嵌入近似无信息，属预期行为。
