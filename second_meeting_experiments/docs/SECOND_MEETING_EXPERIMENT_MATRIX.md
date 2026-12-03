# 第二次指导会议实验矩阵与 GPU 执行手册

> 本文是执行清单，不是结果表。所有结果单元格在真实 GPU JSON 产生前保持空白。方法原理和代码依据见 [`SECOND_MEETING_IMPLEMENTATION.md`](SECOND_MEETING_IMPLEMENTATION.md)。

## 1. 统一实验协议

| 项目 | 固定值 |
| --- | --- |
| dataset | CIFAR-10 |
| source image size | 32×32 |
| pipeline seeds | 42、43、44 |
| eval repeats per synthetic set | 1 |
| 正式 λ | 5.0、1.0、0.2 |
| 主评测架构 | ConvNet3IN |
| 方差 | 三个 pipeline seed 的 sample std (`ddof=1`) |
| 长任务 | tmux 后台运行 |
| profiling | NVTX 常驻；需要时加 `--profile` |
| 缺失资产 | 立即失败，不生成伪数据/随机 checkpoint/替代损失 |

每个 seed 必须从蒸馏/选择开始独立运行，再独立评测。禁止对同一 `artifact.pt` 重复评测三次后把它当三 seed。

## 2. 所需真实资产

Qwen 任务使用与既有 parity gate 相同的隔离环境，按
`requirements-qwen-vl-lock.txt` 安装 torch 2.8.0、torchvision 0.23.0、
transformers 4.57.6、qwen-vl-utils 0.0.14 和 accelerate 1.10.1；不要把这个 overlay
直接覆盖普通 CADM torch 2.3 环境。通过 `PYTHON_BIN=/path/to/qwen/env/bin/python`
把队列指向该解释器。

### 2.1 数据与 Qwen

```text
/mnt/data2/dynasty/CADM_data/cifar-10/
/mnt/data2/dynasty/foundation_models/Qwen3-VL-Embedding-8B/
/mnt/data2/dynasty/foundation_models/Qwen3-VL-Embedding-2B/
```

若路径不同，只通过对应方法 YAML patch 修改 `data_path` / `model_path`，不要在代码里写第二套隐式搜索规则。

### 2.2 RDED observer

从 [RDED 官方 observer 目录](https://drive.google.com/drive/folders/1HmrheO6MgX453a5UPJdxPHK4UTv-4aVt?usp=drive_link) 下载 CIFAR-10 Conv3（官方表中 top1 82.24）checkpoint，放置为：

```text
capm/checkpoints/rded_official/cifar10_conv3.pth
```

配置声明 `state_key: model`。加载时使用完全一致的 `Conv3-BN-ReLU-AvgPool` 结构和 `strict=True`，并把文件 SHA-256 写入元数据；文件不是官方结构时应修正输入文件，而不是放宽加载。

### 2.3 CAPM/K-means teacher pool

训练集 K-means 实验需要完整真实 checkpoint：

```text
checkpoints/embedders_official/{CIFAR10}/{arch}_epoch{20..200}.pt
```

架构为 ConvNet3、VGG11、ResNet18、MobileNetV2、ViTTiny、MLPMixerS。任何缺失均直接失败。

## 3. 配置清单

### 3.1 DM 与动量

| ID | 方法/patch | 关键变量 | 其他变量 |
| --- | --- | --- | --- |
| D0 | `dm` | momentum=0.5 | 官方 DM 基线 |
| D1 | `dm_momentum0.yaml` | momentum=0.0 | 与 D0 相同 |
| D2 | `dm_momentum09.yaml` | momentum=0.9 | 与 D0 相同 |
| D3 | `dm_global_mean` | 全局均值 | momentum=0.5，其余同 D0 |

每项 3 seed，共 12 个蒸馏任务。

### 3.2 训练集 K-means prototypes

| ID | 方法 | λ_np | 目标来源 |
| --- | --- | --- | --- |
| K0 | DM + `np_kmeans_greedy.yaml` | 5.0 | train only |
| K1 | 同上 | 1.0 | train only |
| K2 | 同上 | 0.2 | train only |

每项 3 seed，共 9 个任务。λ 通过严格参数 `--np-override lambda_np=...` 设置。

### 3.3 RDED

| ID | 方法 | 初始化/优化 | 评测 |
| --- | --- | --- | --- |
| R0-U | `rded` | 官方 selection，factor1 | CADM 统一评测 |
| R0-P | 与 R0-U 共用 artifact | 不重复合成 | RDED 论文训练协议 |
| R1 | `dm_rded` | RDED selection 后官方 DM 20000 steps | CADM 统一评测 |

R0 和 R1 各 3 个 pipeline seed，共 6 个合成任务；R0 artifact 额外得到 3 个论文协议 JSON。R0-U 与 R0-P 不能混在同一均值中。
RDED 合成时已将官方 JPEG 保存/解码边界物化进 artifact；R0-P 只读这份解码后像素，不可再次 JPEG 压缩。

### 3.4 Qwen Herding-style 初始化

| ID | source IPC | Qwen layout | model | λ_task |
| --- | ---: | --- | --- | ---: |
| H0 | 10 | single | Embedding-8B | 5.0 |
| H1 | 10 | single | Embedding-8B | 1.0 |
| H2 | 10 | single | Embedding-8B | 0.2 |

每项 3 seed，共 9 个任务。初始化为每类最接近测试质心的 10 张训练图。

### 3.5 Qwen RDED-style 2×2 mosaic

| ID | source IPC | Qwen 输入/类 | model | λ_task |
| --- | ---: | ---: | --- | ---: |
| M0 | 40 | 10×64×64 | Embedding-8B | 5.0 |
| M1 | 40 | 10×64×64 | Embedding-8B | 1.0 |
| M2 | 40 | 10×64×64 | Embedding-8B | 0.2 |

每项 3 seed，共 9 个任务。DM 和下游评测都按 IPC40；表头必须写 `source IPC40`。

### 3.6 Qwen model-size ablation

| ID | source IPC | 初始化 | model | output dim | λ_task |
| --- | ---: | --- | --- | ---: | ---: |
| Q2-0 | 10 | nearest-to-centroid | Embedding-2B | 2048 | 5.0 |
| Q2-1 | 10 | nearest-to-centroid | Embedding-2B | 2048 | 1.0 |
| Q2-2 | 10 | nearest-to-centroid | Embedding-2B | 2048 | 0.2 |

每项 3 seed，共 9 个任务。与 H0/H1/H2 比较时，除模型 ID/revision、输出维度和随之改变的 cache 外保持一致。

### 3.7 Qwen 图像优化器动量

固定 Embedding-8B、single layout、随机真实图初始化。按统一规范，每个动量都跑
λ_task={5,1,0.2}：

| ID | momentum | 目的 |
| --- | ---: | --- |
| QM0 | 0.0 | 无动量；λ=5/1/0.2 |
| QM1 | 0.5 | 官方 DM 动量；λ=5/1/0.2 |
| QM2 | 0.9 | 高动量；λ=5/1/0.2 |
| QA0 | 0.0, λ_task=0 | 验证 Qwen runner 的纯 DM 梯度对齐 |

正式动量网格为 3 momentum × 3 λ × 3 seed = 27 个任务；QA0 另有 3 个
sanity-control 任务，不作为新方法成绩。

## 4. 队列分组和 tmux 命令

统一入口：

```bash
scripts/run_second_meeting_matrix.sh
```

`QUEUE_GROUP` 可选：

```text
dm_variants
train_kmeans
rded
qwen_herding
qwen_mosaic
qwen_2b
qwen_momentum
all
```

两张 GPU 建议一次各挂一个不会互相争用 Qwen 显存的组。例如：

```bash
cd /path/to/CADM/capm

tmux new-session -d -s sm_qwen_h \
  'GPU=0 QUEUE_GROUP=qwen_herding bash scripts/run_second_meeting_matrix.sh'

tmux new-session -d -s sm_rded \
  'GPU=1 QUEUE_GROUP=rded bash scripts/run_second_meeting_matrix.sh'

tmux ls
tmux attach -t sm_qwen_h
```

一张 24GB 卡同一时间默认只运行一个 Qwen 8B job，避免为了“并发”造成 OOM 和反复重启。DM/RDED 等轻量任务可分别占另一张卡。脚本默认 `SKIP_EXISTING=1`；发现非空 artifact 时会先用 `validate_run_resume.py` 核对 `meta.json` 中的完整严格配置，并检查图像数量、类优先标签、有限性和合法归一化像素区间，全部一致才复用。评测 JSON 非空时才复用。若要强制重跑，显式设 `SKIP_EXISTING=0`，并先人工确认旧产物处置方案。

## 5. Qwen 正式运行前的 GPU gate 与缓存顺序

Qwen 是本轮唯一仍必须在目标 GPU/真实模型上做运行时验证的部分。原因不是代码允许
降级，而是 8B/2B 权重、官方 processor 和 bf16 CUDA kernel 无法在本机 CPU 单测中
等价替代。每个唯一的“模型×输入布局”必须先通过：

- 8B single 32→64 processor 路径；
- 8B same-class mosaic 64×64 同尺寸直通路径；
- 2B single 路径。

统一 gate：

```bash
tmux new-session -d -s qwen_preflight \
  'cd /path/to/CADM/capm && \
   GPU=0 \
   CONFIG=config/experiments/qwen_second_meeting/qwen_rded_mosaic_ipc40.yaml \
   LABEL=qwen_mosaic \
   bash scripts/run_qwen_experiment_preflight.sh'
```

它按顺序：预计算并签名 cache；用**配置真实 layout**比较官方 PIL processor 与可微
tensor adapter 的 token metadata、pixel tensor、embedding cosine 和输入梯度；再跑 10
个真实 DM+Task-Specific step，检查 artifact 边界、history 和 diagnostics；最后生成
`*_PRECHECK_PASSED`。任何一步不通过都停止正式队列。

正式队列默认 `RUN_PREFLIGHT=1`，会先调用该 gate。只有已经在完全相同的本地模型、
adapter SHA 和配置上保存了通过证据时，才可显式 `RUN_PREFLIGHT=0`；此时仍会执行缓存
预计算和正式构造时的完整 provenance 校验。

缓存预计算的底层命令是：

```bash
.venv/bin/python scripts/precompute_qwen_test_centroids.py \
  --config <实验 patch> \
  --override seed=42 \
  --device cuda
```

它完成：

1. test class centroids；
2. 若 `init=qwen_herding`，完成训练集全排序；
3. 保存模型 revision、adapter SHA、dataset fingerprint、layout、mosaic factor、输出维度等签名。

正式 3-seed job 设置 `require_precomputed_cache=true`，只读缓存。这样不会出现三个并发进程同时加载 8B 并竞争写同一文件。

single-8B、mosaic2-8B、single-2B 必须使用三个不同 cache 路径，不能互换。

## 6. 结果文件和聚合

默认：

```text
results/second_meeting/<method>/<run_tag>_CIFAR10_ipc<ipc>_seed<seed>/artifact.pt
/mnt/data2/dynasty/CADM_logs/second_meeting/<run_tag>_seed<seed>_ConvNet3IN_eval.json
```

三 seed 聚合示例：

```bash
.venv/bin/python scripts/aggregate_pipeline_seeds.py \
  --glob '/mnt/data2/dynasty/CADM_logs/second_meeting/qwen_herding_l100_seed*_ConvNet3IN_eval.json' \
  --arch ConvNet3IN \
  --seeds 42 43 44 \
  --out /mnt/data2/dynasty/CADM_logs/second_meeting/qwen_herding_l100_aggregate.json
```

聚合器要求文件名中恰有一个 `seed<number>`，严格检查 seed 集合等于 `{42,43,44}`，并使用 `statistics.stdev`（样本标准差）。

## 7. 每个 job 完成后的自动/人工验收

### 7.1 自动门禁

```bash
# 蒸馏 loss 数值稳定
.venv/bin/python scripts/validate_loss_stability.py \
  --history results/second_meeting/.../history.json \
  --out logs/second_meeting/..._stability.json

# 统一评测曲线
.venv/bin/python scripts/plot_eval_curves.py \
  --eval-json logs/second_meeting/..._eval.json \
  --arch ConvNet3IN \
  --output logs/second_meeting/..._curve.png

# Qwen loss/cosine
.venv/bin/python scripts/plot_qwen_diagnostics.py \
  --history results/second_meeting/.../history.json \
  --diagnostics results/second_meeting/.../diagnostics.json \
  --output-dir logs/second_meeting/..._qwen
```

### 7.2 人工检查

- [ ] 三 seed artifact 都存在，数量与 `num_classes × source IPC` 一致；
- [ ] 所有图像 finite，且在合法归一化像素范围内；
- [ ] mosaic artifact 是 400 张 32×32 source 图，而不是 100 张 64×64 图；
- [ ] Qwen cache 的 layout/model/revision 与 run 一致；
- [ ] loss 没有 NaN/Inf/数值爆炸；
- [ ] cosine 热力图范围为 `[-1,1]`；
- [ ] eval JSON 的 `curves` 同时含 train loss 和周期性 test loss；
- [ ] 聚合只使用每 seed 的一个 `accs.ConvNet3IN`；
- [ ] RDED 统一评测与论文协议分别聚合；
- [ ] 飞书记录写明 source IPC、初始化、增强、momentum、λ、模型版本、评测协议和 artifact/JSON 路径。

## 8. 结果表模板

### 8.1 统一 ConvNet3IN 评测

| ID | 方法 | source IPC | λ | momentum | seed42 | seed43 | seed44 | mean ± sample std | 状态 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| D0 | DM | 10 | – | 0.5 |  |  |  |  | 待跑 |
| D1 | DM | 10 | – | 0.0 |  |  |  |  | 待跑 |
| D2 | DM | 10 | – | 0.9 |  |  |  |  | 待跑 |
| D3 | DM-global-mean | 10 | – | 0.5 |  |  |  |  | 待跑 |
| K0 | DM+train-KMeans | 10 | 5.0 | 0.5 |  |  |  |  | 待跑 |
| K1 | DM+train-KMeans | 10 | 1.0 | 0.5 |  |  |  |  | 待跑 |
| K2 | DM+train-KMeans | 10 | 0.2 | 0.5 |  |  |  |  | 待跑 |
| R0-U | RDED selection | 10 | – | – |  |  |  |  | 待跑 |
| R1 | DM+RDED init | 10 | – | 0.5 |  |  |  |  | 待跑 |
| H0/H1/H2 | Qwen8B Herding | 10 | 5/1/0.2 | 0.5 |  |  |  |  | 待跑 |
| M0/M1/M2 | Qwen8B mosaic | 40 | 5/1/0.2 | 0.5 |  |  |  |  | 待跑 |
| Q2-0/1/2 | Qwen2B Herding | 10 | 5/1/0.2 | 0.5 |  |  |  |  | 待跑 |

### 8.2 RDED 论文协议（独立表）

| ID | artifact | teacher/student | seed42 | seed43 | seed44 | mean ± sample std | 状态 |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| R0-P | RDED factor1 IPC10 | Conv3→Conv3 |  |  |  |  | 待跑 |

## 9. 已知计算量与优先顺序

推荐顺序：

1. `dm_variants`：验证官方基线与动量；
2. `qwen_herding`：老师点名且 source IPC10，可直接回答初始化问题；
3. `qwen_mosaic`：核心新设计，但结果只能与 IPC40 对照；
4. `rded`：得到两种评测口径和 DM+RDED；
5. `train_kmeans`：无测试泄漏的结构化目标；
6. `qwen_2b`：model-size 消融；
7. `qwen_momentum`：完整 3 momentum × 3 λ 网格与 λ=0 sanity control。

若算力有限，不能删减每项内部的三个 seed；应删减实验配置数量，不能把单 seed 包装成正式结果。
