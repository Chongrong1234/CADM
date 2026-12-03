# CADM 第二次指导会议实验包

> 状态：可执行代码与配置快照；不包含数据、模型权重、cache、日志或预填实验结果。
> 提交前本地 CPU 回归：`198 passed, 17 skipped, 3 warnings`；跳过项为需要 CUDA/真实 Qwen 资产的条件用例。

这个目录是独立可运行的实验快照。进入本目录后即可安装环境、验收资产并按
tmux 队列运行，不依赖仓库根目录的 `capm/` 或其他历史分支。

## 1. 本轮包含的实验

| `QUEUE_GROUP` | 内容 |
| --- | --- |
| `dm_variants` | 标准 DM momentum=0.5，momentum=0/0.9，以及 global-mean 消融 |
| `train_kmeans` | DM + train-only K-means/greedy prototype，λ=5/1/0.2 |
| `rded` | RDED 原始筛选基线、RDED 论文评测协议、DM+RDED 初始化 |
| `qwen_herding` | Qwen3-VL-Embedding-8B nearest-to-centroid 初始化，λ=5/1/0.2 |
| `qwen_mosaic` | source IPC40，4 张同类 32×32 拼成 64×64 Qwen 输入 |
| `qwen_2b` | Qwen3-VL-Embedding-2B model-size 消融 |
| `qwen_momentum` | Qwen 图像优化器 momentum={0,0.5,0.9} × λ={5,1,0.2}，外加 λ=0 QA |
| `all` | 串行执行上述全部分组 |

所有正式组固定 pipeline seeds `{42,43,44}`，每个合成集只评测一次，最终汇报
`mean ± sample std`。

## 2. 目录结构

```text
config/                         方法默认配置与本轮 experiment patches
dataset/ loss/ method/ model/   完整运行时代码
registry/ utils/                方法注册、严格配置、评测、缓存与剖析
scripts/                        预检、队列、评测、聚合和可视化入口
tests/                          全量回归测试
docs/SECOND_MEETING_*.md        实现审查与实验执行手册
```

## 3. 环境

普通 DM/RDED 可使用原 CADM Python 3.12 + torch 2.3 CUDA 12.1 环境。Qwen 组必须使用
隔离的 torch 2.8 环境，不要覆盖现有 CADM 环境。

```bash
cd second_meeting_experiments

# 例：新建 Qwen 隔离环境（CUDA wheel index 按服务器驱动选择）
python3.12 -m venv .venv-qwen
source .venv-qwen/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-qwen-vl-lock.txt
python -m pip install -r requirements.txt
```

正式服务器应使用与 CUDA 驱动匹配的 PyTorch wheel；若已有验证过的 Qwen 环境，
直接通过 `PYTHON_BIN=/path/to/env/bin/python` 传给队列。

## 4. 必需的真实资产

| 资产 | 默认位置 |
| --- | --- |
| CIFAR-10 | `/mnt/data2/dynasty/CADM_data/cifar-10/` |
| Qwen3-VL-Embedding-8B | `/mnt/data2/dynasty/foundation_models/Qwen3-VL-Embedding-8B/` |
| Qwen3-VL-Embedding-2B | `/mnt/data2/dynasty/foundation_models/Qwen3-VL-Embedding-2B/` |
| RDED CIFAR-10 Conv3 observer | `checkpoints/rded_official/cifar10_conv3.pth` |
| train-KMeans teacher pool | `checkpoints/embedders_official/CIFAR10/{arch}_epoch{20..200}.pt` |

不允许用随机模型、伪数据或替代损失补齐缺失资产。路径不同时修改 YAML patch
中的 `data_path` / `model_path` / checkpoint 路径。

若服务器沿用项目已有的共享盘布局，在本目录下建立一个 checkpoint 符号链接即可：

```bash
export CADM_DATA_ROOT=/mnt/data2/dynasty/CADM_data
ln -s /mnt/data2/dynasty/CADM_checkpoints checkpoints
```

建链接前先确认本目录下不存在同名 `checkpoints`；不要覆盖或删除共享盘中的官方资产。

## 5. 运行前验收

```bash
# 只检查代码包、配置、注册和队列契约
python scripts/verify_bundle.py

# 额外检查 CUDA、Qwen 依赖、数据、权重、observer 和 teacher pool
python scripts/verify_bundle.py --assets --device cuda

# 回归测试
python -m pytest tests -q
```

Qwen 正式队列会自动执行三种真模型 preflight：8B-single、8B-mosaic64、2B-single。
preflight 验证官方 processor parity、非零有限输入梯度、10-step 真实反向、cache provenance
和 artifact 边界；未通过时不会进入 20,000-step 正式实验。

## 6. tmux 正式队列

```bash
tmux new-session -d -s sm_qwen_h \
  'cd /path/to/second_meeting_experiments && \
   PYTHON_BIN=/path/to/qwen/env/bin/python \
   GPU=0 QUEUE_GROUP=qwen_herding \
   bash scripts/run_second_meeting_matrix.sh'

tmux new-session -d -s sm_rded \
  'cd /path/to/second_meeting_experiments && \
   PYTHON_BIN=/path/to/cadm/env/bin/python \
   GPU=1 QUEUE_GROUP=rded \
   bash scripts/run_second_meeting_matrix.sh'
```

其余分组只替换 `QUEUE_GROUP`。不建议在同一张 24GB 卡上并发两个 Qwen 8B job。

## 7. 结果与报告红线

- Qwen mosaic 的真实预算是 **source IPC40**，不得写成 IPC10。
- Qwen 测试集质心必须标注 `oracle/test-informed`。
- RDED CADM 统一评测与 RDED 论文训练协议分表报告。
- 每个 seed 只取 `accs.ConvNet3IN` 一个数；三 seed 用 sample std。
- 只填真实 artifact/JSON 产生的数字，不补写预测结果。

详细数学定义、RDED/DM/Qwen 实现边界见
[`docs/SECOND_MEETING_IMPLEMENTATION.md`](docs/SECOND_MEETING_IMPLEMENTATION.md)；完整任务数、结果路径、
聚合命令和验收表见
[`docs/SECOND_MEETING_EXPERIMENT_MATRIX.md`](docs/SECOND_MEETING_EXPERIMENT_MATRIX.md)。
