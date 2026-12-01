# AGENTS.md

本文件面向 AI 编码协作者，介绍本仓库的结构、运行方式与协作规范。读者无需任何项目先验知识。
`capm/AGENTS.md` 是本文件的协作约束细化（Git 规范、红线、剖析约定等），在 `capm/` 内工作时以它为准；
实验状态以 `capm/HANDOFF.md`（最新快照）和 `capm/TRIAL_LOG.md`（实验结论台账）为准。

## 1. 项目是什么

数据集蒸馏（dataset distillation / condensation）研究仓库。核心方法是 **CAPM**
（Cross-Architecture Prototype Matching，跨架构原型匹配），外加约 20 个已注册的
对照基线（DC/DSA/DM/IDC/NCFM/WMDD 等）。设计文档见根目录
`跨架构原型匹配方案.md`；注意该文档描述的是初始设计，**当前实现已演进为 DM-first 形态**
（以 `capm/TRIAL_LOG.md` 为准）：

```text
L_total = L_DM + lambda_np * L_NP_balanced
```

- `L_DM`：每步随机初始化 frozen `ConvNet3IN`，在随机网络特征空间做 class-wise mean
  matching，开官方 DiffAugment，`loss_reduction=sum`，`batch_real_per_class=256`。
- `L_NP`：辅助项——teacher pool（ConvNet3 / VGG11 / ResNet18 / MobileNetV2 / ViTTiny /
  MLPMixerS × epoch 20..200 共 6×10 个 checkpoint）上的归一化 prototype matching，
  经 `ema_tanh` 平衡（`np_balance`）。

工程红线：**只使用真实数据和真实 checkpoint**；缺资源或配置错误时直接失败，
绝不生成伪数据、随机模型或替代损失来兜底。

## 2. 技术栈与环境

- 纯 Python 项目，**没有** `pyproject.toml` / `setup.py` 等打包配置；脚本通过
  `sys.path.insert` 直接以 `capm/` 为包根运行。
- Python 3.12（`capm/.venv/` 为当前虚拟环境，解释器路径 `capm/.venv/bin/python`）。
- 核心依赖（`capm/requirements.txt`）：torch≥2.0、torchvision、numpy、pyyaml、pytest、
  matplotlib、tensorboard、hdbscan、scikit-learn、pillow、nvtx。
- 精确复现用 `capm/requirements-lock.txt`（AutoDL 环境快照：torch 2.3.0+cu121，
  安装时需 `--index-url https://download.pytorch.org/whl/cu121`）。
- 硬件环境：gpu-server-1，2× NVIDIA GPU；共享数据盘 `/mnt/data2/`（可用空间需先检查）。
- 系统级装有 Nsight Systems（`nsys`），见第 8 节剖析约定。

## 3. 目录结构

```text
CADM/
├── README.md                  # 项目入口说明
├── 跨架构原型匹配方案.md        # CAPM 初始设计文档（当前形态以 TRIAL_LOG.md 为准）
├── 实验运行规范.md              # 用户定下的实验运行规范（tmux、3 seed、λ 网格、lark 上报等）
├── capm/                      # 可运行工程（所有命令的工作目录）
    ├── config/methods/        # 每方法一个 YAML 默认配置；capm.yaml 是 CAPM 严格合并默认全集
    ├── config/np_*.yaml       # NP 正则即插即用配置（独立 YAML，不参与严格合并）
    ├── dataset/               # 真实数据加载、名称标准化、路径解析（data.py / paths.py）
    ├── loss/                  # CAPM 原型损失与 OT 损失（capm.py / optimal_transport.py）
    ├── method/                # 全部方法实现；base.py 定义统一契约；coreset/ 为选择器基类
    ├── model/                 # nets/ 本地网络实现与注册表；embedder_pool.py 冻结视角池
    ├── registry/              # 方法注册表（register_method / get_method，含别名）
    ├── scripts/               # 数据准备、训练、蒸馏、评测、队列 shell 脚本入口
    ├── tests/                 # pytest 测试（当前 163 项，全量必须绿）
    ├── utils/                 # 严格配置、原型预计算缓存、训练评测、种子、剖析、
    │                          #   distributed（DDP 基建）工具
    ├── docs/methods/*.html    # 各方法说明页，由 scripts/gen_roadmap_docs.py 生成
    ├── roadmap.html           # 方法/结果索引页，同由 gen_roadmap_docs.py 生成
    ├── AGENTS.md / HANDOFF.md / TRIAL_LOG.md   # 协作约束 / 实验快照 / 实验台账
    └── checkpoints logs results  →  符号链接到 /mnt/data2/dynasty/CADM_{checkpoints,logs,results}
└── capm_noaug/                # 完全无数据增强对照分支：9 方法（dm/m3d/cafe/idm/iid/dance/ncfm/capm/random），
                               #   剥掉一切增强（DiffAugment/multi-formation/partition/mix init/eval 增强/cutmix）；
                               #   解释器用 capm/.venv，产物落 CADM_noaug_{checkpoints,logs,results}，详见其 AGENTS.md
```

## 4. 常用命令

所有命令工作目录均为 `capm/`，解释器用 `.venv/bin/python`：

```bash
cd capm

# 测试（当前 163 项，提交前必须全绿）
.venv/bin/python -m pytest tests/ -q
.venv/bin/python -m pytest tests/test_capm.py -q     # 单文件
.venv/bin/python scripts/smoke_capm_models.py \
  --config config/methods/capm_cifar10_ipc10.yaml --device cpu   # 冒烟测试

# 跑任一已注册基线 / 选择器
.venv/bin/python scripts/run_method.py --method dm --device cuda \
  --override ipc=10 --override distill.iterations=3000

# 任一方法 + DDP/混合精度（torchrun 多进程，batch-ensemble 语义见第 5 节）
.venv/bin/python -m torch.distributed.run --nproc_per_node=2 --master_port=29571 \
  scripts/run_method.py --method dm --device cuda --amp --distributed

# 跑 CAPM（生产/DDP 入口；配置经 config/methods/capm.yaml 严格合并）
.venv/bin/python scripts/train_checkpoint_pool.py \
  --config config/methods/capm_cifar10_ipc10.yaml --archs all --device cuda
.venv/bin/python scripts/run_capm.py \
  --config config/methods/capm_cifar10_ipc10.yaml --device cuda [--amp] [--distributed]

# CAPM 单进程 registry 入口（与其他方法同契约，仅适合小规模调试）
.venv/bin/python scripts/run_method.py --method capm \
  --config config/methods/capm_debug_cifar10.yaml

# 评测合成集
.venv/bin/python scripts/evaluate_synthetic.py \
  --config config/methods/capm_cifar10_ipc10.yaml \
  --syn checkpoints/distill/<run>/syn_final.pt --archs ConvNet3 VGG11 ResNet18 --device cuda

# 快速本地调试（CPU、10 次迭代、画 loss 曲线）
.venv/bin/python scripts/run_capm.py --config config/methods/capm_debug_cifar10.yaml \
  --run-name debug_single_fp32 --device cpu
.venv/bin/python scripts/plot_loss_curve.py --history <run>/history.json --out loss_curve.png
```

DDP 至少 2 个进程，CUDA 多卡默认 NCCL、CPU 调试用 gloo：

```bash
python -m torch.distributed.run --nproc_per_node=2 --master_addr=127.0.0.1 \
  --master_port=29571 scripts/run_capm.py --config ... --device cuda --amp --distributed
```

## 5. 代码契约与扩展约定

- **方法契约**（`method/base.py` 模块 docstring）：所有方法继承 `BaseDistiller`
  （`distill()` 返回 `{"images": [N,C,H,W], "labels": [N]}`）或 `BaseSelector`
  （返回 `{"indices": 一维整型}`），可附带 `"info"` dict。`run()` 由基类实现，
  产物写入 `results/{method}/{dataset}_ipc{ipc}_seed{seed}/`（`artifact.pt` + `meta.json`）。
- **注册**：新增方法在 `method/` 新建文件，类上加
  `@register_method("name", "distiller"|"selector")`；`method/__init__.py` 自动导入
  全部子模块，无需维护手写清单。注册别名（如 `k-center`→`kcenter`）在
  `registry/methods.py`。配套新增 `config/methods/<name>.yaml` 与对应 pytest。
- **严格配置**（`utils/config.py`）：`config/methods/{method}.yaml` 提供默认全集，
  `--config` 与 `--override key=value`（支持点号嵌套）**只能修改已存在的键**，
  且类型必须兼容（bool 与 int 严格区分）；拼写错误、未知键直接报错。
  `dataset_info` 由运行时注入，禁止出现在用户 YAML。
- **CAPM 双入口**：`scripts/run_capm.py`（DDP/生产）与 registry 适配器（单进程调试）
  共用 `method/capm.py` 中的编排逻辑（init checkpoint → embedder pool → targets
  预计算 → 初始化 medoids），改动时保持两者一致。
- **DDP 契约**（`utils/distributed.py` + `method/base.py`，全部方法已接入）：
  batch-ensemble 语义——各 rank 同 seed 初始化同一份合成数据，真实数据采样按
  rank 分流（`data_generator`），优化器 step 前经 `self._opt_step` 对梯度
  all-reduce 求平均，仅 rank0 落盘；单进程路径与旧版逐位一致。依赖本地数值的
  控制流分支用 `self._shared_isfinite` / `self._shared_mean` 跨 rank 对齐。
  评测与池训练脚本（evaluate_synthetic、evaluate_real_upper、train_checkpoint_pool、
  train_dance_models、train_ncfm_pool）按任务交错分片、all_gather 汇总。
- **网络**：`model/nets/__init__.py` 的注册表含 ConvNet3/IN/BN、VGG11-19、
  ResNet18-152、MobileNetV2、ViTTiny、MLPMixerS、MLP、LeNet、AlexNet（部分移植自
  DeepCore，现本地维护）。可作 embedding 的网络必须提供 `embedding_recorder` 与
  `get_last_layer()` 接口。
- **部分基线有结构契约**，工程直接验证而非静默降级：IID 需要最终卷积 feature map；
  CAFE 需要平均池化卷积块；DataDAM 需要暴露 `features` 的 ReLU 卷积网络；
  IDC 需要 `get_last_layer()`；WMDD `batchnorm_weight>0` 时教师须含 `BatchNorm2d`。

## 6. 实验协议（报结果时必须遵守）

- **种子**：一律完整 pipeline 跑 3 个 seed `{42, 43, 44}`；所有配置 `eval.repeats=1`。
  方差来自三个 pipeline seed 的聚合，**不要**在同一合成集上跑多次 eval 报方差。
- **λ 网格**：损失间超参 `lambda_np` 统一取 `{5.0, 1.0, 0.2}`。
- **聚合口径**：每 seed 取 `*_eval.json` 里 `accs.ConvNet3IN` 一个标量，报
  `mean ± sample std`（3 个 seed）。eval JSON 在 `/mnt/data2/dynasty/CADM_logs/...`。
- **实验运行**（根目录 `实验运行规范.md`）：
  1. 长时间实验用 tmux 挂后台运行；
  2. 尽可能充分利用 GPU 算力（队列脚本支持 `PARALLEL=2` 同卡并发等）；
  3. 重复计算放进缓存（原型/质心缓存在 `checkpoints/cache/`，缓存签名含数据集、
     IPC、架构清单与 checkpoint 元数据，不一致会直接报错）；
  4. 实验结果用 larkcli 上传到指定飞书 wiki 表格，按既定表头记录；
  5. 代码验证无误后 push 到 origin（见第 9 节 Git 规范，push 前须确认）；
  6. 删除/修改实验内容时清除全部痕迹，只在交接记录里保留试错痕迹与结果。
- **合成图每步必须钳回合法归一化区间**（`dataset_info` 携带 mean/std，
  `method/common.py::clamp_to_valid_range`）；新增 distiller 遗漏此步曾导致
  seed44 NaN 事故。
- 现有主要参照（CIFAR-10 IPC10，3seed，ConvNet3IN 评测）：random 26.49±1.17，
  DM 49.26±0.91，当前最佳 CAPM（HDBSCAN greedy λ=1）50.66±0.26，
  真实数据上界 87.96±0.20。完整结果见 `capm/TRIAL_LOG.md`。

## 7. 数据与产物路径

- 数据集规范名：`CIFAR10` / `CIFAR100` / `SVHN` / `TinyImageNet` / `MNIST`。
- 数据根目录解析优先级（`dataset/paths.py`）：显式参数 > `CADM_DATA_ROOT` 环境变量 >
  内置默认 `/mnt/data2/dynasty/CADM_data`（CIFAR10→`cifar-10/`、TinyImageNet→`tiny-imagenet-200/`、
  SVHN/MNIST→根目录本身）。
- 运行产物通过符号链接落到数据盘，避免占系统盘：
  `capm/checkpoints → /mnt/data2/dynasty/CADM_checkpoints`，
  `capm/logs → /mnt/data2/dynasty/CADM_logs`，`capm/results → /mnt/data2/dynasty/CADM_results`。
  另有 `results_v2/`、`results_np/` 等历史结果目录。
- checkpoint 命名约定：`{pool.ckpt_dir}/{dataset}/{arch}_epoch{epoch}.pt`。
  `EmbedderPool` 启动时加载全部配置的 checkpoint，缺失/不匹配直接报错。

## 8. 性能剖析约定（每次运行都必须带，不许拆除）

- **NVTX 区间**（`utils/profiling.py::nvtx_range`）：常驻开启、微秒级开销，已覆盖
  各入口脚本阶段与 CAPM 蒸馏热循环（`capm.dm_loss` / `capm.np_loss` /
  `capm.backward` 等）。新增入口、热循环、评测循环时必须同样加 `nvtx_range`，
  用静态区间名；统一走 `utils.profiling`，不要自行 `import nvtx` 或写 try/except
  （未安装时自动 no-op）。
- **torch.profiler**：入口加 `--profile` 或设 `CAPM_PROFILE=1` 开启；trace 写入
  蒸馏目录 `profiling/`（可用 `CAPM_PROFILE_DIR` 改）。
- 时间轴分析：`nsys profile -t cuda,nvtx,osrt -o logs/profiling/<run> --force-overwrite true python scripts/run_capm.py ...`，再
  `nsys stats --report nvtx_pushpop_sum <run>.nsys-rep`。

## 9. Git 规范

- 远程：`origin = https://github.com/Chongrong1234/CADM`，工作分支即 `main`。
- 提交信息用英文、简短祈使句，可带 `chore:`/`refactor:`/`test:` 等前缀，与历史一致。
- **任何 `git commit` / `push` / `reset` / `rebase` 等变更操作必须逐次征得用户明确同意**；
  `git status` / `log` / `diff` 等只读操作可自由执行。
- 工作区常有未提交的在途改动，不要 `checkout`/`stash`/`clean` 覆盖它们；
  大产物（results/checkpoints/logs）多为符号链接且已 gitignore，不要提交。

## 10. 红线（不要做的事）

- 实验运行期间不要删除：`/mnt/data2/dynasty/CADM_logs/pipeline_3seed`、
  `/mnt/data2/dynasty/CADM_results`、`/mnt/data2/dynasty/CADM_checkpoints/distill`、
  `/mnt/data2/dynasty/CADM_logs/lark_codex_bridge`。
- 任何情况下不要删除官方资产：`CADM_checkpoints/embedders_official`、
  `target_archs_official`、`checkpoints/cache`（聚类/质心缓存，重算约 25 分钟 CPU）。
- 不要 `kill -9` Lark event consumer（`scripts/lark_codex_bridge.py`）；须停止时用 SIGTERM。
- 队列脚本环境变量不要用 `GROUPS`（bash 只读数组名），用 `QUEUE_GROUPS`。
- 不要改动 `tests/` 里的既有断言来"让测试通过"；接口变更时更新调用方，不改旧逻辑。
- 不要为缺失的数据/checkpoint 生成伪数据或随机替代模型——修复输入后再跑。

## 11. 数值与性能约定（2026-08-23 P0 起）

- `utils/seed.py::set_seeds` 除播种外会开启 matmul TF32 与 `cudnn.benchmark`；
  需逐位对照旧行为时设 `CAPM_PERF_STRICT=1` 关闭。
- 蒸馏回路经 cuDNN wgrad 等 kernel，运行间本身非确定；验证"数值不变"只对纯前向路径
  （如 iter-1 loss）要求逐位一致，其余看 pytest 与 loss 曲线形态。
- 日志标量在 device 侧 fp64 累加、每 iter 至多一次同步取回；real batch 经
  `real_batch_per_class(..., device=...)` 常驻 GPU。
- AMP：`--amp` 启用 bf16 autocast（仅 CUDA），`BaseMethod._autocast` 统一封装；
  bf16 无需 GradScaler。

## 12. 文档地图


| 文件                                        | 内容                                                                                       |
| ------------------------------------------- | ------------------------------------------------------------------------------------------ |
| `README.md`                                 | 项目入口与目录导览（个别脚本引用已过时，以本文件为准）                                     |
| `跨架构原型匹配方案.md`                     | CAPM 初始方法设计（视角池、归一化、K-means 原型、medoid 初始化）                           |
| `实验运行规范.md`                           | 用户定下的运行规范（tmux、3seed、λ 网格、缓存、lark 上报、git push）                      |
| `capm/AGENTS.md`                            | 协作约束细化（Git、红线、剖析、数值约定）                                                  |
| `capm/HANDOFF.md`                           | 最新实验状态快照（worker、产物路径、监控命令）                                             |
| `capm/TRIAL_LOG.md`                         | 实验结论台账（当前 canonical CAPM 配置、全部结果表）                                       |
| `capm/roadmap.html` + `docs/methods/*.html` | 方法/结果索引页；改动 roadmap/结果后运行`scripts/gen_roadmap_docs.py` 重新生成<br /><br /> |


试验运行规范：

1.试验运行需要使用tmux挂载后台运行

2.实验配置每一个实验整体pipeline跑3seed,损失之间超参数lambda统一设置为5，1，1/5三个

3.试验运行过程中，尽可能充分利用GPU计算资源

4.整个实验进程里重复计算部分尽可能放在缓存里面，方便使用

5.实验结果调用 larkcli 传到 https://qcnx1ccq7vdr.feishu.cn/wiki/GEHJwLt2kiNuhkkGlWLcrbIRnjc 下的“CADM 实验管理”子文档，按照既定表头记录实验情况

6.修改完代码验证无误push到我的git仓库，在本机我做好了配置

7.如果需要删除实验内容/修改实验内容，把实验留下的所有痕迹都清除，只在交接记录里保留试错痕迹与结果即可
