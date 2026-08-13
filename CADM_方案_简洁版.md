# CADM: Cross-Architecture Distribution Matching

## 唯一设计与工程说明

本文档是 `/root/CADM` 的唯一设计文档。它同时说明 CADM 的方法、当前工程结构、可执行实验、配置协议、产物格式、基线实现边界和验证范围。

代码工程位于 [`cadm/`](/root/CADM/cadm)，其中的 [`README.md`](/root/CADM/cadm/README.md) 提供安装、入口与目录速览；本文档是唯一完整的设计说明，历史方案不再单独维护。

## 1. 项目目标

数据集蒸馏希望用少量合成图像集合 $S$ 替代真实训练集 $T$，使在 $S$ 上训练得到的模型能在真实测试集上取得良好性能。传统分布匹配方法通常在一个网络或同一网络族的随机初始化所提供的嵌入空间中匹配真实与合成数据。

CADM 的目标是把蒸馏目标扩展为跨架构一致：合成数据不仅要在单个嵌入器中接近真实数据，还应复现真实数据在不同架构之间共享的类别关系结构。

核心立场是：

> 不同架构的绝对特征坐标没有天然可比性；可跨架构比较的是由这些特征诱导出的关系表示。

因此，CADM 不引入共享 projection head，也不直接比较不同架构的 feature vector。它用类别均值的中心化余弦 Gram 矩阵作为与嵌入维度无关的关系表示。

## 2. 当前实现状态

### 2.1 已实现

- CADM 主方法：冻结 embedder 池、真实数据侧目标预计算、跨架构共识 Gram 损失、合成图像 Adam 优化、缓存、日志和中间存档。
- 单层 ImageBindDC 风格工程：CADM 与全部基线共用 `model/`、`loss/`、`method/`、`dataset/`、`utils/` 和统一注册表。
- 数据集加载：CIFAR-10、CIFAR-100、SVHN、MNIST、TinyImageNet，以及用于离线测试的均衡 FakeData。
- 6 个 CADM embedder 架构：ConvNet3、VGG11、ResNet18、MobileNetV2、ViTTiny、MLPMixerS。
- 统一方法入口、CADM 直接实验入口、embedder 训练入口、合成数据评测入口、数据准备和数据目录检查脚本。
- Coreset、优化、轨迹匹配、分布匹配等基线的统一注册、配置和标准产物协议。
- CPU 测试覆盖：注册、配置、网络接口、输入梯度通路、CADM 损失恒等式、数据集别名、TinyImageNet validation 标注解析和 CADM 最小端到端冒烟。

### 2.2 实现边界

- CADM 是项目主方法，具有独立的跨架构目标和完整训练路径。
- `method/dm_family/`、`optimization_family.py` 和 `trajectory_family.py` 中的多数论文名基线目前是共享优化骨架上的工程化近似，用于统一比较、调试和后续替换；它们不是对每篇论文的逐细节精确复现。
- Coreset 方法 `random`、`herding`、`kcenter` 是对 DeepCore 对应选择器的适配。
- 当前仓库包含配置、脚本和 CPU 级验证，不应将其表述为已经完成真实规模的 GPU 对比实验或论文结果。

## 3. 方法设计

### 3.1 记号

- $T$: 真实训练集。
- $S$: 可学习的合成图像集合。
- $C$: 类别数。
- $\mathrm{IPC}$: 每类合成图像数，$|S| = C \times \mathrm{IPC}$。
- $a$: 架构索引。
- $s$: 训练阶段索引，$s \in \{\text{early}, \text{mid}, \text{late}\}$。
- $f_{a,s}$: 架构 $a$ 在阶段 $s$ 的冻结 embedder。
- $d_{a,s}$: 该 embedder 的倒数第二层嵌入维度。

对任意集合 $X$，第 $c$ 类在 embedder $(a,s)$ 下的类条件均值为：

$$
\mu_{a,s}(X_c)
= \frac{1}{|X_c|}\sum_{x \in X_c} f_{a,s}(x)
\in \mathbb{R}^{d_{a,s}}.
$$

### 3.2 Embedder 池

CADM 使用“架构 x 训练阶段”的二维池：

| 架构家族 | 实例 | 主要归纳偏置 |
|---|---|---|
| 浅层卷积 | ConvNet3 | 局部卷积与浅层层级 |
| 深层卷积 | VGG11 | 深度堆叠 |
| 残差网络 | ResNet18 | 恒等路径与残差学习 |
| 高效卷积 | MobileNetV2 | 深度可分离卷积 |
| Transformer | ViTTiny | 全局自注意力 |
| MLP Mixer | MLPMixerS | 无卷积、无注意力的 token/channel mixing |

每个架构在真实数据上训练，并保存三个训练阶段的 checkpoint：

| 阶段 | 默认训练进度 |
|---|---:|
| `early` | 10% |
| `mid` | 50% |
| `late` | 100% |

默认池大小为 $6 \times 3 = 18$ 个冻结 embedder。网络参数全部执行 `requires_grad_(False)` 并置于 `eval()` 模式；但合成图像 $S$ 的前向绝不包在 `torch.no_grad()` 中。冻结参数不等于切断输入梯度，CADM 需要 $\nabla_S$ 才能更新合成图像。

### 3.3 跨架构关系表示

先对类别均值作跨类别中心化：

$$
\nu_{a,s}(X_c)
= \mu_{a,s}(X_c)
- \frac{1}{C}\sum_{k=1}^{C}\mu_{a,s}(X_k).
$$

再对每个类别向量归一化，并构造余弦 Gram 矩阵：

$$
G_{a,s}(X)[c,c']
= \cos(\nu_{a,s}(X_c), \nu_{a,s}(X_{c'}))
\in \mathbb{R}^{C \times C}.
$$

$G_{a,s}(X)$ 的尺寸只由类别数决定，与各网络的 embedding dimension 无关。因此可以在 ConvNet、ResNet、ViT 和 Mixer 之间比较，而无须投影层。

### 3.4 真实数据的阶段共识目标

真实训练集一侧在蒸馏开始前一次性计算：

$$
\mu_{a,s}(T),\qquad G_{a,s}(T).
$$

对于每个阶段 $s$，以所有架构的真实关系矩阵均值作为跨架构共识目标：

$$
\bar{G}_s(T)
= \frac{1}{N}\sum_{a=1}^{N}G_{a,s}(T),
$$

其中 $N$ 是池中的架构数，默认 $N=6$。

这些量对蒸馏过程都是常量。实现会把数据集名、架构名、阶段、checkpoint 路径、文件大小和修改时间组成 SHA-1 签名；签名匹配时复用缓存，checkpoint 变更时自动重新计算。

### 3.5 损失函数

在一次蒸馏迭代中，先均匀抽取一个阶段 $s$，再从全部架构中无放回抽取 $A_t$，默认 $|A_t|=M=3$。只对本次被抽取的 embedder 前向。

逐视角的一阶匹配项为：

$$
L_{\mathrm{match}}^{(t)}
=
\sum_{a \in A_t}
\frac{
\left\|
\mu_{a,s}(S) - \mu_{a,s}(T)
\right\|_F^2
}{d_{a,s}}.
$$

该项始终在各自原生嵌入空间中计算，不对不同架构的均值做平均。

跨架构项为：

$$
L_{\mathrm{cadm}}^{(t)}
=
\sum_{a \in A_t}
\left\|
G_{a,s}(S) - \bar{G}_s(T)
\right\|_F^2.
$$

总损失为：

$$
L^{(t)}
= L_{\mathrm{match}}^{(t)}
+ \lambda_{\mathrm{cadm}} L_{\mathrm{cadm}}^{(t)}.
$$

默认 $\lambda_{\mathrm{cadm}}=1.0$。在当前 CADM 目标中，这个系数是唯一的算法权重；没有 projection head、margin、bootstrap 或可学习辅助模块。

### 3.6 显式跨架构一致性

令本步被抽取的合成关系矩阵为 $G_1,\ldots,G_M$，真实共识目标为 $\bar{G}_T$。实现中的跨架构项具有如下恒等分解：

$$
\sum_{i=1}^{M}\|G_i-\bar{G}_T\|_F^2
=
\frac{1}{M}\sum_{i<j}\|G_i-G_j\|_F^2
+
M\left\|
\frac{1}{M}\sum_{i=1}^{M}G_i-\bar{G}_T
\right\|_F^2.
$$

左侧是实际优化目标。右侧分为：

- `pairwise`: 合成数据在不同架构下关系结构的逐对方差，直接度量跨架构一致性。
- `anchor`: 合成关系结构均值与真实跨架构共识的距离，阻止“所有关系矩阵退化但彼此一致”的坍缩解。

代码在不额外反向的情况下记录这两个诊断量，并额外记录
$\nabla_S L_{\mathrm{match}}$ 与
$\nabla_S(\lambda_{\mathrm{cadm}}L_{\mathrm{cadm}})$ 的余弦夹角 `cos_theta`。

### 3.7 训练过程

```text
输入:
  真实训练集 T
  冻结 embedder 池 {(a, early/mid/late)}
  每类合成图像数 IPC

预计算:
  对所有 a, s:
    在 T 上计算 μ_{a,s}(T) 和 G_{a,s}(T)
  对每个 s:
    Gbar_s(T) = mean_a G_{a,s}(T)

初始化:
  从 T 的每个类别采 IPC 张真实图，组成可学习张量 S
  labels = [0, ..., 0, 1, ..., C-1]
  optimizer = Adam([S], image_lr)

循环 t = 1 ... T_outer:
  s <- Uniform({early, mid, late})
  A_t <- 从架构池无放回采样 min(M, N) 个架构
  对 a in A_t:
    h <- f_{a,s}(S)                  # 参数冻结，但保留对 S 的梯度
    μ_{a,s}(S) <- class_mean(h)
    G_{a,s}(S) <- cosine_gram(μ_{a,s}(S))
  L <- L_match + lambda_cadm * L_cadm
  S <- AdamStep(S, ∇_S L)
  按间隔写日志和 syn_iter*.pt

输出:
  syn_final.pt 或统一 artifact.pt
```

每步仅前向所采样的 $M$ 个 embedder，而不是全部 18 个成员。池的覆盖度与每步成本因此解耦。

## 4. 工程架构

### 4.1 单层组织原则

代码位于 `/root/CADM/cadm`。工程不保留内层 `cadm/cadm/` 算法包；CADM 与所有基线共享一套目录、注册表、配置协议、产物协议和脚本入口。

```text
cadm/
├── pipeline.py
├── pipeline_noise.py
├── base/                         # BaseDataset, BaseLoss
├── registry/                     # MODEL, DATASET, LOSS, METHOD
├── factory/                      # registry factory
├── config/
│   ├── methods/                  # 方法默认配置
│   ├── recipes/                  # 完整实验配方
│   └── experiments/              # pipeline/default/smoke 配置
├── dataset/                      # 数据加载、路径解析、dataset builder
├── model/
│   ├── nets/                     # 自有网络 + DeepCore 回落
│   ├── builder.py
│   └── embedder_pool.py
├── loss/                         # CADM 与基线共享损失原语
├── method/                       # CADM 与所有基线方法
├── utils/                        # 配置、预计算、评测、训练辅助
├── scripts/                      # Python CLI 和 smoke shell 脚本
└── tests/
```

依赖方向如下：

```text
pipeline.py / scripts/run_method.py
            |
            v
config + dataset + registry + factory
            |
            v
       method/<method>.py
       |       |       |
       v       v       v
    model/   loss/   utils/
       |               |
       +-------> DeepCore <------- dataset/
```

### 4.2 注册与统一产物

`registry/register.py` 是唯一注册中心：

- `MODEL`: 网络 builder。
- `DATASET`: 数据集 builder。
- `LOSS`: 可复用 loss wrapper。
- `METHOD`: 所有 CADM 与基线方法。

`method/__init__.py` 自动发现 `method/` 下的实现模块。新增方法只需在对应类上添加：

```python
@register_method("name", "distiller")
```

或：

```python
@register_method("name", "selector")
```

所有方法继承 `BaseMethod` 并通过 `run()` 写入统一目录：

```text
results/{method}/{dataset}_ipc{ipc}_seed{seed}/
├── artifact.pt
└── meta.json
```

- `BaseDistiller` 的 `artifact.pt` 包含 `images: [N,C,H,W]` 和 `labels: [N]`。
- `BaseSelector` 的 `artifact.pt` 包含 `indices`。
- `meta.json` 记录方法、类型、数据集、IPC、seed、完整配置、耗时和方法返回的标量信息。

CADM 通过统一入口运行时还会在该目录下生成 `cadm_run/`，保存 `syn_iter*.pt`、`syn_final.pt` 和 `history.json`。

### 4.3 模块职责

| 模块 | 当前职责 |
|---|---|
| `dataset/data.py` | 真实数据加载、FakeData、TinyImageNet validation 标签解析 |
| `dataset/paths.py` | 数据集别名和本地目录解析 |
| `model/nets/` | ConvNet3、MobileNetV2、ViTTiny、MLPMixerS |
| `model/embedder_pool.py` | CADM checkpoint 加载、冻结和分层采样 |
| `loss/cadm.py` | 类均值、中心化、Gram、`L_match`、`L_cadm` |
| `loss/matching.py` | mean/covariance/Gram/MMD/SW/energy 原语 |
| `loss/cf.py` | Characteristic Function discrepancy |
| `method/cadm.py` | CADM 训练主循环与框架适配 |
| `method/dm_family/` | 分布匹配工程基线共享骨架 |
| `method/optimization_family.py` | DC、DSA、IDC、DREAM、DCC、DSAC 注册 |
| `method/trajectory_family.py` | MTT、ATT、FTD、TESLA 注册 |
| `method/coreset_baselines.py` | DeepCore Uniform、Herding、kCenterGreedy 适配 |
| `utils/config.py` | 默认配置、严格合并、`--override` 类型检查 |
| `utils/precompute.py` | 真实目标计算与缓存 |
| `utils/evaluate.py` | DeepCore SGD 训练与真实测试集评测 |

## 5. 数据集与数据准备

### 5.1 支持的数据集

| 数据集 | 类别数 | 图像形状 | 说明 |
|---|---:|---|---|
| CIFAR10 | 10 | 3 x 32 x 32 | DeepCore loader |
| CIFAR100 | 100 | 3 x 32 x 32 | DeepCore loader |
| SVHN | 10 | 3 x 32 x 32 | DeepCore loader |
| MNIST | 10 | 1 x 28 x 28 | DeepCore loader |
| TinyImageNet | 200 | 3 x 32 x 32 | 本项目 loader，读取 validation 注释 |

数据集名支持常见别名，例如 `cifar-10`、`cifar100`、`tiny-imagenet-200`。

TinyImageNet 使用官方 `train/` 和 `val/`。测试集由 `val/val_annotations.txt` 映射到 `val/images/`，不使用无标签的官方 `test/images/`。

### 5.2 FakeData

`--synthetic-dataset` 强制使用均衡 FakeData。每个类别的样本数量一致，数据集包含 `.targets` 与 `.classes`，从而满足 CADM 初始化和 DeepCore coreset 方法的接口要求。

真实数据加载失败时，普通运行入口默认回落到 FakeData，便于离线调试；`scripts/prepare_datasets.py` 会关闭该回退，以避免下载或准备错误被掩盖。

### 5.3 数据准备命令

```bash
cd /root/CADM/cadm

python scripts/prepare_datasets.py \
  --data-path /root/autodl-tmp \
  --source-path /root/autodl-pub

python scripts/check_datasets.py \
  --data-path /root/autodl-tmp
```

## 6. 配置体系

工程只保留一个 `config/` 目录。

### 6.1 方法默认配置

路径为：

```text
config/methods/{method}.yaml
```

`utils.config.load_method_config()` 以对应 YAML 为默认值。用户可通过：

```bash
--config path/to/override.yaml
--override key=value
```

覆盖字段。覆盖规则是严格深合并：

- 只允许修改默认配置中已经存在的键。
- 嵌套键用点号，例如 `distill.iterations=100`。
- 值经 YAML 解析并做类型检查。
- `dataset_info` 是运行时注入字段，不能写入用户配置。

该约束用于避免配置键拼写错误静默失效。

### 6.2 完整实验配方

路径为：

```text
config/recipes/cadm_cifar10_ipc10.yaml
```

这是当前提供的 CADM 端到端配方，包含：

| 配置节 | 默认内容 |
|---|---|
| `dataset` / `data_path` | CIFAR10 / `./data` |
| `seed` | 42 |
| `ipc` | 10 |
| `lambda_cadm` | 1.0 |
| `pool.archs` | 6 个代表性架构 |
| `pool.stage_ratios` | `[0.1, 0.5, 1.0]` |
| `pool.M` | 3 |
| `embedder_train.epochs` | 200 |
| `distill.iterations` | 3000 |
| `distill.image_lr` | 0.1 |
| `precompute.batch_size` | 512 |
| `eval.epochs` | 200 |

该配方同时被 `train_embedders.py`、`run_distill.py` 和 `run_eval.py` 使用。根据机器环境，通常需要把 `data_path`、`paths.deepcore` 和输出根目录改成实际路径。

### 6.3 Pipeline 与 smoke 配置

- `config/experiments/default.yaml`: `pipeline.py` 的默认入口，默认方法是 `dm`。
- `config/experiments/smoke.yaml`: CPU/FakeData 冒烟实验描述，包含 `random` 与 `dm`、IPC=2、seed=0、少量迭代等字段。

`smoke.yaml` 是实验矩阵配置文件；当前仓库没有单独的矩阵执行脚本。单方法 smoke 可直接使用 `scripts/smoke/dm.sh` 或 `scripts/smoke/cafe_dsa.sh`。

## 7. 实验设计

### 7.1 CADM 主实验

当前可复现的主实验设计为：

| 阶段 | 目的 | 输入 | 输出 |
|---|---|---|---|
| Embedder 训练 | 为每个架构得到阶段性冻结表示 | 真实训练集 | `{arch}_{early,mid,late}.pt` |
| 目标预计算 | 得到真实类均值和跨架构共识目标 | 真实训练集 + embedder 池 | cache `*_consensus.pt` |
| 蒸馏 | 优化每类 IPC 张合成图像 | 目标缓存 + 冻结池 | `syn_iter*.pt`、`syn_final.pt`、history |
| 评测 | 在合成集上训练新模型并在真实测试集测 top-1 | 合成图像 + 真实测试集 | 控制台汇总和 eval JSON |

默认主配方是 CIFAR-10、IPC=10、6 架构、3 阶段、每步 3 架构、3000 次图像更新。该配置是实验设计，不等于当前仓库已保存该规模的结果。

### 7.2 Embedder 训练实验

```bash
cd /root/CADM/cadm

python scripts/train_embedders.py \
  --config config/recipes/cadm_cifar10_ipc10.yaml \
  --archs all \
  --device cuda
```

训练脚本使用 DeepCore 风格 SGD：

$$
\mathrm{SGD}(
\mathrm{lr}=0.1,
\mathrm{momentum}=0.9,
\mathrm{weight\ decay}=5\times10^{-4},
\mathrm{nesterov}=\mathrm{True}
)
$$

并使用按 batch 更新的 CosineAnnealingLR，最小学习率为 `min_lr`。默认在 200 个 epoch 的约 20、100、200 epoch 保存 early、mid、late checkpoint：

```text
checkpoints/embedders/CIFAR10/
├── ConvNet3_early.pt
├── ConvNet3_mid.pt
├── ConvNet3_late.pt
├── ...
└── MLPMixerS_late.pt
```

### 7.3 CADM 蒸馏实验

```bash
python scripts/run_distill.py \
  --config config/recipes/cadm_cifar10_ipc10.yaml \
  --device cuda
```

默认输出：

```text
checkpoints/distill/CIFAR10_ipc10/
├── syn_iter1000.pt
├── syn_iter2000.pt
├── syn_iter3000.pt
├── syn_final.pt
└── history.json
```

`history.json` 的每一步记录：

```text
iter, loss, l_match, l_cadm, pairwise, anchor, cos_theta, stage, archs
```

若 checkpoint 缺失，只有在调试时使用：

```bash
--allow-random
```

随机权重 embedder 仅验证流程和梯度通路，不具有方法学实验意义。

### 7.4 合成数据评测

```bash
python scripts/run_eval.py \
  --config config/recipes/cadm_cifar10_ipc10.yaml \
  --syn checkpoints/distill/CIFAR10_ipc10/syn_final.pt \
  --archs ConvNet3 VGG11 ResNet18 \
  --epochs 200 \
  --device cuda
```

评测对每个指定架构重新初始化模型，在合成集上按相同 SGD/Cosine 配方训练，再在真实测试集计算 top-1。结果打印到控制台，并写入：

```text
logs/eval_{dataset}_{syn_file_stem}.json
```

建议至少同时报告：

- 单架构内性能：训练与评测架构相同。
- 跨架构泛化：训练或蒸馏偏好的架构与评测架构不同。
- 多架构平均与最差架构性能：检验跨架构稳健性。
- CADM 日志中的 `pairwise`、`anchor` 与 `cos_theta`：检查关系一致性、真实共识锚定和梯度相容性。

后两项是建议的研究报告设计，尚不表示仓库已经生成对应结果表。

### 7.5 统一基线实验

所有注册方法均可通过同一接口运行：

```bash
python scripts/run_method.py \
  --method dm \
  --synthetic-dataset \
  --override ipc=1 \
  --override distill.iterations=1 \
  --override distill.batch_real_per_class=1 \
  --override distill.log_interval=1 \
  --override model=MLP \
  --device cpu
```

或者使用 pipeline：

```bash
python pipeline.py \
  --method CAFE+DSA \
  --synthetic-dataset \
  --override ipc=1 \
  --override distill.iterations=1 \
  --override distill.batch_real_per_class=1 \
  --override model=MLP \
  --device cpu
```

可用 smoke 脚本：

```bash
bash scripts/smoke/dm.sh
bash scripts/smoke/cafe_dsa.sh
```

这些脚本定位工程根目录后运行，适合检查统一入口、配置覆盖、注册和 artifact 输出是否正常。

## 8. 基线方法与比较范围

### 8.1 注册方法

| 类别 | 方法 |
|---|---|
| Coreset | `random`, `herding`, `kcenter` |
| 优化式 | `dc`, `dsa`, `idc`, `dream`, `dcc`, `dsac` |
| 轨迹式 | `mtt`, `att`, `ftd`, `tesla` |
| 分布匹配式 | `dm`, `cafe`, `cafe_dsa`, `datadam`, `idm`, `m3d`, `dance`, `dsdm`, `ncfm`, `iid`, `wmdd`, `optical` |
| 主方法 | `cadm` |

用户可写 `CAFE+DSA`、`cafe-dsa` 或 `cafe_dsa`；注册表会归一化到 `cafe_dsa`。

### 8.2 分布匹配工程基线

`GenericDMDistiller` 每步：

1. 按类别采样真实图像。
2. 创建随机初始化、冻结参数的 embedding 网络。
3. 提取真实与合成图像的 embedding。
4. 对每个类别计算匹配项。
5. 用 Adam 更新合成图像。

当前默认损失组合如下：

| 方法 | 匹配项 |
|---|---|
| `dm` / `dc` / `dsa` | mean |
| `cafe` / `cafe_dsa` | mean + 0.25 gram |
| `datadam` | mean + 0.5 covariance |
| `idm` | mean + 0.25 polynomial MMD |
| `m3d` | mean + 0.25 covariance + 0.25 gram |
| `dance` | mean + 0.2 energy |
| `dsdm` | mean + 0.2 sliced Wasserstein |
| `ncfm` | Characteristic Function |
| `iid` | mean + 0.25 covariance + 0.2 polynomial MMD |
| `wmdd` | mean + 0.5 RBF MMD |
| `optical` | mean + 0.5 CF + 0.2 gram |

`dsa`、`cafe_dsa` 和 `dsac` 打开轻量可微 DSA 风格翻转和 padding/crop。`dream` 默认增加 TV 正则。以上组合描述当前工程行为，不应替代对原论文的精确复现声明。

### 8.3 轨迹与 coreset 基线

- `mtt`、`att`、`ftd`、`tesla` 使用共享的短学生网络适应流程，再比较真实与合成的表示；默认学生步数分别为 2、3、2、1，`ftd` 与 `tesla` 用 polynomial MMD，其余默认 mean matching。
- `random`、`herding`、`kcenter` 调用 DeepCore 的 Uniform、Herding 和 kCenterGreedy。其蒸馏预算为 $C \times \mathrm{IPC}$ 个真实样本，产物是样本索引而不是合成图像。

## 9. 关键文件与实现映射

| 关注问题 | 应修改的文件 |
|---|---|
| CADM 优化逻辑、日志、合成图像初始化 | `cadm/method/cadm.py` |
| 跨架构损失定义 | `cadm/loss/cadm.py` |
| 架构/阶段池、冻结和采样 | `cadm/model/embedder_pool.py` |
| 真实目标和缓存策略 | `cadm/utils/precompute.py` |
| 自有网络 | `cadm/model/nets/` |
| CADM 默认方法配置 | `cadm/config/methods/cadm.yaml` |
| CADM CIFAR-10 IPC=10 配方 | `cadm/config/recipes/cadm_cifar10_ipc10.yaml` |
| 通用方法入口 | `cadm/scripts/run_method.py` |
| CADM embedder 训练 | `cadm/scripts/train_embedders.py` |
| CADM 直接蒸馏 | `cadm/scripts/run_distill.py` |
| 合成数据评测 | `cadm/scripts/run_eval.py` |
| 方法注册 | `cadm/registry/register.py` 与 `cadm/method/__init__.py` |

## 10. 测试与验证

测试目录为 `cadm/tests/`，覆盖内容包括：

| 测试 | 验证目标 |
|---|---|
| `test_imagebinddc_layout.py` | 单层目录、注册门面和旧重复目录移除 |
| `test_method_registry.py` | 全部方法注册、默认 YAML 和别名 |
| `test_nets.py` | 6 架构输出形状、embedding 尺寸、冻结后输入梯度 |
| `test_losses.py` | CADM 分解恒等式、Gram 不变性、数值稳定性、CF 可导性 |
| `test_smoke.py` | 2 架构 x 3 阶段、FakeData、5 步 CADM 端到端优化 |
| `test_dataset_aliases.py` | 数据集名称与路径别名 |
| `test_tiny_imagenet.py` | TinyImageNet validation 标注解析 |

运行方式：

```bash
cd /root/CADM/cadm
python -m pytest tests -v
python -m pytest tests/test_smoke.py -s
```

当前测试用于接口、数值性质和最小训练链路验证。真实规模训练、完整消融和多 seed 统计需要在具备 GPU、数据集和 checkpoint 存储条件的环境中执行。

## 11. 建议的研究性对比与消融

下列设计是基于当前工程能力提出的实验计划，不是已完成结果：

| 实验 | 对照 | 目的 |
|---|---|---|
| 主结果 | CADM vs DM/CAFE/DSA 等统一基线 | 检验蒸馏质量与跨架构泛化 |
| 跨架构评测 | 多个评测架构的均值、最差值 | 验证不依赖单一架构 |
| 池规模 | 1、3、6 个架构 | 检验多样架构覆盖是否有贡献 |
| 阶段消融 | late only vs early/mid/late | 检验训练动态信息 |
| 每步采样数 | $M=1,2,3,\ldots$ | 计算成本与一致性权衡 |
| 损失消融 | only $L_{\mathrm{match}}$、only $L_{\mathrm{cadm}}$、full | 分离一阶保真与二阶共识作用 |
| 真实共识目标 | 单架构 $G_{a,s}(T)$ vs $\bar{G}_s(T)$ | 检验共识锚的作用 |
| 留出架构 | 训练池不含某一架构，使用该架构评测 | 检验架构外泛化 |

报告时应同时给出：

- 数据集、IPC、seed 数、训练/评测架构、checkpoint 阶段和 $M$。
- 合成图像数、蒸馏迭代数、embedder 训练 epoch 和 GPU/运行时间。
- 平均值和方差或置信区间。
- `L_match`、`L_cadm`、`pairwise`、`anchor`、`cos_theta` 的训练曲线或汇总。
- 是否使用 `--allow-random`。正式结果不得把随机 embedder 调试模式与训练好的 embedder 混为一谈。

## 12. 环境与限制

### 环境

```bash
cd /root/CADM/cadm
pip install -r requirements.txt
pip install -e /root/DeepCore
```

要求 Python 3.10 及以上，核心依赖为 PyTorch、torchvision、PyYAML 和 pytest。真实实验建议 GPU；CPU 适用于测试和极小 smoke。

### 限制

- CADM 的完整主配方需要先训练 18 个 embedder checkpoint，再执行预计算和 3000 次图像更新，资源需求显著高于 CPU 冒烟。
- 单层工程基线确保了接口和比较协议统一，但多数论文名基线仍需在对应 `method/` 与 `loss/` 文件中替换为精确算法，才能作为严格复现实验使用。
- `--allow-random` 仅用于调试，随机初始化 embedder 不提供有意义的真实语义目标。
- 真实数据加载的自动 FakeData 回退适合离线调试；正式实验应确认使用真实数据，并在数据准备阶段关闭回退。
- 缓存签名依赖 checkpoint 元数据；重新训练或替换 checkpoint 后应让预计算自动失效并重算。

## 13. 维护规则

1. 不新增第二个算法根目录。CADM 与基线必须继续共享 `model/`、`loss/`、`method/`、`dataset/` 和 `utils/`。
2. 不重新引入并列的 `configs/` 或 `script/` 目录。配置只放在 `config/`，命令脚本只放在 `scripts/`。
3. 新方法应有注册类、`config/methods/{name}.yaml`、测试和标准 artifact 输出。
4. 新共享数学组件放在 `loss/`，新网络放在 `model/nets/`，不要嵌入某一具体方法文件。
5. 顶层本文档是唯一设计说明；工程使用说明可简写在 `cadm/README.md`，但不得与本文档产生相互矛盾的第二套方案。
