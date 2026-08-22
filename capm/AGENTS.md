# AGENTS.md

本文件是 CADM/CAPM 仓库的协作者约束文件。目标：快速理解项目 roadmap、正确理解项目、
正确操作 git、给出正确的反馈与结果。动手前请先通读本文件；细节以 `HANDOFF.md`
（最新实验状态快照）与 `TRIAL_LOG.md`（实验结论台账）为准。

## 1. 项目是什么

数据集蒸馏（dataset distillation / condensation）研究仓库，核心方法是 **CAPM**（`method/capm.py`）：

```text
L_total = L_DM + lambda_np * L_NP_balanced
```

- `L_DM`：标准 DM 风格第一项——每步随机初始化 frozen ConvNet3IN，在随机网络特征空间
  做 class-wise mean matching，开官方 DiffAugment，`loss_reduction=sum`，
  `batch_real_per_class=256`。
- `L_NP`：辅助项——teacher pool（ConvNet3 / VGG11 / ResNet18 / MobileNetV2 / ViTTiny /
  MLPMixerS × epoch 20..200 共 6×10 个 checkpoint）上的归一化 prototype matching，
  经 `ema_tanh` 平衡（`np_balance`）。

## 2. 目录结构

```text
method/            方法实现（全部走统一 registry；capm.py 另有 DDP 专用 runner）
registry/          方法注册表（register_method / get_method，别名 k-center→kcenter 等）
loss/              CAPM 损失与 optimal transport
utils/             capm_targets（聚类/质心缓存）、evaluate、config、diffaugment、profiling
dataset/           数据加载与 dataset_info（含 mean/std，供合成图钳制）
model/             网络定义与 embedder pool
config/methods/    每方法一个 yaml；eval.repeats 统一为 1；capm.yaml 是 CAPM 严格合并默认全集
scripts/           run_method.py（统一入口）、run_capm.py（CAPM DDP/生产入口）、队列与评测脚本
tests/             pytest，106 项
results/ results_v2/ results_np/ results_ncfm_official/   结果（多为符号链接或大产物）
checkpoints  logs  results   → 符号链接到 /root/autodl-tmp/CADM_*
```

## 3. 常用命令

```bash
# 测试（全量必须绿：106 passed）
.venv/bin/python -m pytest tests/ -q

# 跑一个已注册方法（baseline / selector）
.venv/bin/python scripts/run_method.py --method dm --config config/methods/dm.yaml

# 跑 CAPM（DDP / 生产入口；配置经 config/methods/capm.yaml 严格合并）
.venv/bin/python scripts/run_capm.py --config config/methods/capm_cifar10_ipc10.yaml

# CAPM 单进程 registry 入口（与 run_method.py 其他方法同契约，仅适合小规模调试）
.venv/bin/python scripts/run_method.py --method capm --config config/methods/capm_debug_cifar10.yaml

# 评测合成集 / 聚合 / 队列脚本见 scripts/run_*.sh 头部注释
```

新增方法：在 `method/` 新建文件，类上用 `@register_method("name", "distiller"|"selector")`，
实现 `distill()` 契约（见 `method/base.py` 模块 docstring），加
`config/methods/<name>.yaml` 与对应 pytest。

## 4. 实验协议（反馈结果时必须遵守）

- **种子**：一律 seeds {42, 43, 44} 三个完整 pipeline seed；`eval.repeats=1`。
  方差来自三个 pipeline seed 的聚合，**不要**在同一个合成集上跑 20 次 eval 报方差。
- **聚合口径**：每个 seed 取 `*_eval.json` 里 `accs.ConvNet3IN` 一个标量，
  报 `mean ± sample std`（3 个 seed）。eval JSON 在 `/root/autodl-tmp/CADM_logs/...`。

## 5. Git 操作规范

- 远程：`origin = github.com/Chongrong1234/CADM.git`，工作分支即主分支。
- 提交信息风格参照历史：简短英文祈使句，可带 `chore:`/`refactor:` 前缀
  （如 `Add HDBSCAN-natural CAPM variant, ...`）。提交信息用英文，与仓库历史一致。
- **任何 `git commit` / `git push` / `git reset` / `git rebase` 等变更操作，
  必须先征得用户明确同意**，逐次确认，不得擅自执行。
- 工作区常有未提交的在途改动（见 `git status`），不要 `checkout`/`stash`/`clean`
  覆盖它们；不要提交大产物（results/checkpoints/logs 多为符号链接或已 gitignore）。
- `git status` / `git log` / `git diff` 等只读操作可随时执行。

## 6. 红线（不要做的事）

- 实验运行期间不要删除：`/root/autodl-tmp/CADM_logs/pipeline_3seed`、
  `/root/autodl-tmp/CADM_results`、`/root/autodl-tmp/CADM_checkpoints/distill`、
  `/root/autodl-tmp/CADM_logs/lark_codex_bridge`。
- 任何情况下不要删除官方资产：`embedders_official`、`target_archs_official`、
  `checkpoints/cache`（聚类/质心缓存，重算一次 ~25min CPU）。
- 不要 `kill -9` Lark event consumer；必须停止时用 SIGTERM。
- 队列脚本的环境变量不要用 `GROUPS` 这个名字（bash 只读数组），用 `QUEUE_GROUPS`。
- 合成图每步必须钳回合法归一化区间（`dataset_info` 携带 mean/std）；新增
  distiller 不要忘记，否则会复现 seed44 NaN 事故。
- 不要改动 tests/ 里的既有断言来"让测试通过"；接口变更时更新调用方，不改旧逻辑。

## 7. 性能剖析约定（每次运行都必须带）

仓库统一使用两套剖析工具定位性能瓶颈，**每次运行都要带着，不许拆除或绕过**：

- **NVTX 区间标注**（`utils/profiling.py` 的 `nvtx_range`）：常驻开启，微秒级开销，
  在 Nsight Systems 下自动出现在时间轴上。已覆盖：`run_capm.py` / `run_method.py`
  各阶段（load_dataset、build_embedder_pool、precompute_targets、distiller_run 等）、
  `method/capm.py` 蒸馏主循环（dm_net_init / real_batch / dm_loss / np_loss / backward /
  optimizer_step）、`method/base.py` 的 `{method}.distill`、`utils/evaluate.py` 训练评测循环。
  - 新增入口脚本、方法热循环、评测循环时**必须同样加 `nvtx_range`**；用静态区间名
    （如 `capm.dm_loss`）便于 nsys 按名聚合。
  - nvtx 未安装时 `nvtx_range` 自动退化为 no-op；统一走 `utils.profiling`，
    不要在别处手写 try/except 或直接 import nvtx。
- **torch.profiler 算子级剖析**：入口脚本加 `--profile` 或设 `CAPM_PROFILE=1` 开启；
  trace 写入蒸馏目录 `profiling/` 子目录（可用 `CAPM_PROFILE_DIR` 改），退出时打印
  top 算子表。

环境：系统级已装 **Nsight Systems 2025.5.2**（`nsys`，NVIDIA CUDA apt 仓库）；
Python 侧 `nvtx` 已收录进 `requirements.txt`（conda base 与 .venv 均已安装）。

```bash
# 抓时间轴（阶段级瓶颈先看这个）
nsys profile -t cuda,nvtx,osrt -o logs/profiling/<run> --force-overwrite true \
  python scripts/run_capm.py --config config/methods/capm_cifar10_ipc10.yaml --amp
nsys stats --report nvtx_pushpop_sum logs/profiling/<run>.nsys-rep

# 算子级瓶颈
python scripts/run_capm.py --config ... --profile   # 或 CAPM_PROFILE=1
```
