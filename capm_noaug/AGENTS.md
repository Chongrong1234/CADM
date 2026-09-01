# AGENTS.md

本文件是 CADM/capm_noaug 仓库的协作者约束文件。动手前请先通读；母工程 `../capm` 的
约定（实验协议、git 规范）除本节明确覆盖者外同样适用。

## 1. 项目是什么

`/root/CADM/capm` 的**严格无数据增强**对照分支：同一套数据集蒸馏基准框架，
所有方法剥掉一切数据增强机制，用于隔离"增强"对蒸馏结果的贡献。

剥离清单（相对 capm）：

- DiffAugment / DSA（capm 的 `utils/diffaugment.py`、`dsa*`、`diffaug_*` 配置键）
- multi-formation / factor decode（NCFM、CAPM 的图像分解重建）
- partition augment（IID 的分区扩张）
- mix init（`init_syn_from_real` 的混合初始化分支）
- eval 侧增强与 cutmix（`evaluate_syn` 的 `augment_train` 等参数）

方法全集（registry，8 distiller + 1 selector）：

| 方法 | 文件 | 一句话 |
| --- | --- | --- |
| dm | `method/dm.py` | 随机网络特征 class-wise mean matching |
| m3d | `method/m3d.py` | 多核 MMD 分布匹配（无 decode，每类 ipc 张直接优化） |
| cafe | `method/cafe.py` | CAFE 特征对齐（不含 DSA 变体） |
| idm | `method/idm.py` | IDM 分布匹配 + 网络队列（无 easy-real 挖掘） |
| iid | `method/iid.py` | IID：协方差 + 辅助离散项（无 partition augment） |
| dance | `method/dance.py` | DANCE 专家池（无 decode/augment；每 iter clamp，见偏差记录） |
| ncfm | `method/ncfm.py` | NCFM 官方复现口径（无 MultiFormation/DSA） |
| capm | `method/capm.py` | CAPM 主方法（DM 第一项 + NP prototype matching，无增强） |
| random | `method/random_baseline.py` | 每类均匀无放回抽 ipc 张的 selector 基线 |

已知有意偏差（与 capm 对照时须注意）：

- `method/dance.py` 每个蒸馏 iteration 对合成图做 [0,1] clamp；capm 原版 dance 不 clamp。
  这是构建规格明确要求的（"Keep per-iter clamp"），保留并记录于此。

## 2. 目录结构

```text
method/            9 个方法实现（全部走统一 registry；capm.py 另有 DDP 专用 runner）
registry/          方法注册表（无别名，_METHOD_ALIASES 为空）
loss/              CAPM 损失与 optimal transport
utils/             capm_targets（聚类/质心缓存）、evaluate、config、seed、profiling、
                   distributed（DDP 基建，与 capm 同构）
dataset/           数据加载与 dataset_info（含 mean/std，供合成图钳制）
model/             网络定义与 embedder pool
config/methods/    14 个 yaml；capm.yaml 是 CAPM 严格合并默认全集
scripts/           run_method.py（统一入口）、run_capm.py（CAPM DDP/生产入口）等
tests/             pytest，135 项（含 test_noaug_guard.py 静态禁增护栏）
checkpoints  logs  results   → 符号链接到 /root/autodl-tmp/CADM_noaug_*
```

本工程**没有自己的 venv**：解释器固定用 `/root/CADM/capm/.venv/bin/python`。

共享资产：capm 的 prototype/init 缓存按同名路径命中（如
`checkpoints/cache/{dataset}_hdbscan_prototypes_v1_seed{seed}.pt`）；dance 的
无增强 model pool 已重训完成（20 对 init/trained，CIFAR-10 test_top1≈82%，
训练日志 `/root/autodl-tmp/CADM_noaug_logs/dance_pool_pretrain.log`；
重训命令：`scripts/train_dance_models.py`，无任何增强）。

## 3. 常用命令

```bash
cd /root/CADM/capm_noaug
PY=/root/CADM/capm/.venv/bin/python

# 测试（全量必须绿）
$PY -m pytest tests/ -q

# 跑一个已注册方法
$PY scripts/run_method.py --method dm --config config/methods/dm.yaml

# 任意方法 + DDP（torchrun 多进程；约定与 capm 相同，见其 AGENTS.md §3）
$PY -m torch.distributed.run --nproc_per_node=2 --master_port=29571 \
  scripts/run_method.py --method dm --device cuda --amp --distributed

# 跑 CAPM（DDP / 生产入口）
$PY scripts/run_capm.py --config config/methods/capm_cifar10_ipc10.yaml

# CAPM 单进程 registry 入口（小规模调试）
# 首次运行前需先训 debug 用 MLP pool checkpoint（1 epoch，写入 test_runs/）：
$PY scripts/train_checkpoint_pool.py --config config/methods/capm_debug_cifar10.yaml --archs MLP
$PY scripts/run_method.py --method capm --config config/methods/capm_debug_cifar10.yaml
```

新增方法：在 `method/` 新建文件，类上用 `@register_method("name", "distiller"|"selector")`，
实现 `method/base.py` 的契约，加 `config/methods/<name>.yaml` 与对应 pytest。
**禁止**引入任何数据增强机制；`tests/test_noaug_guard.py` 会静态拦截
（diffaugment / dsa_strategy / augment / factor / decode 等关键字）。

## 4. 实验协议（反馈结果时必须遵守）

- **种子**：一律 seeds {42, 43, 44} 三个完整 pipeline seed；`eval.repeats=1`。
- **聚合口径**：每个 seed 取 `*_eval.json` 里 `accs.ConvNet3IN` 一个标量，
  报 `mean ± sample std`（3 个 seed）。
- 对照口径：与 `/root/CADM/capm`（有增强）同协议对比时，必须注明本工程是无增强臂。

## 5. 与 capm 仓 `results_noaug`（2026-08-24 批次）的对应关系

capm 仓当日用 `config/methods/*_noaug.yaml` 跑过一轮无增强 3seed（CIFAR-10 IPC10，
ConvNet3IN 评测）。与本工程的等价性逐方法核对过（2026-08-25）：

- **可直接对比**（蒸馏语义与评测协议一致，仅删除了死代码/死键）：
  dm、cafe（capm 侧 `image_lr_milestones` 走代码默认值 [1200,1600,1800]，本工程显式写入
  yaml，值相同）、idm、iid（`partition_augment:false` ≡ 本工程删除该路径）、capm hdbscan。
- **不可直接对比**（当日运行仍保留 IDC multi-formation：`init: mix` + `factor: 2` +
  decode，artifact 为 400 张 = 40/类；本工程彻底移除，artifact 100 张 = 10/类）：
  dance、m3d、ncfm。**这三者的旧结果（51.57±0.07 / 51.59±0.66 / 54.55±1.09）已于
  2026-08-25 作废并删除全部产物与 eval JSON**（capm 仓 `TRIAL_LOG.md` 保留作废记录），
  严格口径以本工程重跑为准。实现层已逐行对照官方仓库复核：ncfm `image_lr: 0.001`
  与官方一致（`lr_img 0.01 × lr_scale_adam 0.1`），m3d/dance 超参同官方。
  另：ncfm 当日评测实为 SGD 1000ep step_half，本工程 `ncfm.yaml` 用官方协议
  adamw 2000ep step_quarters + select_best —— 两套评测口径也不同。
- teacher pool 等价：dance 双方各自无增强重训（top1≈81.6~81.9），ncfm/iid/capm
  共享同一份 pool 与缓存（符号链接）。

## 5. 红线（不要做的事）

- **不得修改 `/root/CADM/capm` 与 `/root/autodl-tmp/CADM_*`**（母工程及其产物）；
  本工程产物只写 `capm_noaug/` 内及 `CADM_noaug_*` 符号链接目标。
- 不覆盖 `checkpoints/dance_official` 已重训好的无增强 pool；如需重训用
  `scripts/train_dance_models.py`（无增强），先备份再覆盖。
- 不做任何 git 变更操作（commit/push/reset/rebase），除非用户逐次明确同意。
- 不把任何增强机制加回来；配置键经 `utils/config.py` 严格合并，非法键直接报错。
