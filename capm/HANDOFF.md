# CADM/CAPM Final Handoff

Snapshot: 2026-08-18T17:13:54Z

## Current Goal

当前目标是验证 DM-first CAPM：

- 第一项必须是标准 DM 风格：每步随机初始化 frozen ConvNet，在随机 ConvNet embedding 里做 class-wise feature mean matching。
- 第二项是辅助 NP/prototype loss，使用 teacher pool 的归一化 prototype matching。
- 当前不再跑 raw NP control，不再跑旧 all-baseline 队列。
- `dm_oracle_centroid_l100` 已补齐 3seed，用作显式贴近评测分布的 transductive/oracle 诊断。
- 当前实验方差来自完整 pipeline seed 重复，而不是同一个 synthetic set 上做 20 repeats eval。

## Active Protocol

Seeds:

```text
42, 43, 44
```

Per seed 的实验集合：

```text
dm
random
capm lambda_np=1.0  balance on
```

2026-08-19：λ=2/0.25/0.01 的旧超参结果（磁盘产物、日志、飞书表行）已按用户要求全部清除；λ 网格统一为 {5.0, 1.0, 0.2}。

所有 `config/methods/*.yaml` 的 `eval.repeats` 已统一改成 `1`。评测阶段每个 pipeline seed 只跑一次 evaluator；最终均值和方差从三个 pipeline seed 聚合。

Runtime optimizations currently enabled:

- DM/CAPM real-data sampling uses a per-process class tensor cache on the target device, so each iteration samples by tensor indexing instead of repeatedly reading individual dataset items.
- Synthetic evaluation trains for the configured epochs but only scans the test set at the final epoch.
- Evaluation logging is reduced to configured epoch intervals and final epoch.

## Worker State

Lark bridge 仍在 tmux。主 3-seed DM/random/CAPM 队列已经完成，`dm_oracle_centroid_l100` 也已经完成。

2026-08-19 起 NP 项统一为增强 + 视角归一化实现，旧随机网络 `dm_oracle_centroid` 已删除，
由 `dm_pool_oracle_centroid`（embedding pool 测试质心）取代；CAPM 新增
`prototype_matching=random`（随机分配质心、不一一匹配）对照。

Active workers (2026-08-19):

| tmux session | GPU | Jobs | Status |
| --- | ---: | --- | --- |
| `capm_nprand_l500/l100/l020` | 0/1 | `capm nprandom 3λ × 3seed` | **complete**（l100: 50.31±0.44 超 DM +1.05） |
| `pool_oracle_centroid_*` | 0/1 | `dm_pool_oracle_centroid 3λ × 3seed` | **complete**（λ5=48.89±1.12, λ1=49.10±0.68, λ02=49.50±0.45；seed44 NaN 重跑已成功） |
| `pool_conv_l5/l1/l02` | 0/1 | `dm_pool_oracle_centroid_conv 3λ × 3seed` | **complete**（λ5=48.86±0.67, λ1=48.87±0.81, λ02=49.16±0.95；单视角不超 DM） |
| `capm_greedy_l500/l020` | 0/1 | kmeans-greedy λ5/λ0.2 补跑 | **cancelled**（用户决定不补跑，让算力给 HDBSCAN；λ0.2 仅 seed42=48.79） |
| `hdbscan_q_gpu0/gpu1` | 0/1 | HDBSCAN CAPM 2匹配 × 3λ × 3seed | **complete**（greedy λ1=50.66±0.26 为当前最佳） |
| `real_upper_q` | 0 | 真实数据上界 × 3seed | **complete**（87.96±0.20） |
| `ep100_q_gpu1` | 1 | pool 仅 epoch100 ckpt 3λ × 3seed | **complete**（λ1=49.93±0.79） |
| `dsa_pool_q` | 0 | DSA 重训 pool | **complete**（→ dsapool/dsapoolhdb 已用） |
| `dsapool_q_gpu1` | 1 | DSA pool K-means 3λ × 3seed | **complete**（λ1=49.60±0.57，全 λ 不如标准 pool） |
| `dsapoolhdb_q_gpu0` | 0 | DSA pool + HDBSCAN 3λ × 3seed | **complete**（λ1=48.93±0.94） |

HDBSCAN 聚类消融（2026-08-19 起）：`utils/capm_targets.py` 新增 `cluster_method="hdbscan"`，
递归二分实现（PCA→16 维、leaf 选择、噪声并入最近子簇、min_cluster_size 25→3 逐级降级），
保证每类恰好 IPC=10 簇且全覆盖；配置 `config/methods/capm_cifar10_ipc10_hdbscan.yaml`；
队列脚本 `scripts/run_capm_hdbscan_queue.sh`（QUEUE_GROUPS/WAIT；注意勿用 GROUPS 作 env 名，
它是 bash 只读数组）。单次 HDBSCAN 在该特征空间只能找到 0-3 个自然簇，top-k 方案不可行，
递归强制细分是解释实验结果时需要记住的前提。旧 λ=2/0.25/0.01 产物、日志、表行已删。

Active workers (2026-08-21):

| tmux session | GPU | Jobs | Status |
| --- | ---: | --- | --- |
| `base_q_gpu0` | 0 | 官方 baseline 3seed（dc dsa dcc dsac cafe cafe_dsa wmdd m3d herding） | running（至 cafe_dsa） |
| `base_q_gpu1` | 1 | 官方 baseline 3seed（datadam idm iid dsdm dance ncfm optical kcenter idc） | running（至 iid） |
| `ncfm_noaug_q_gpu0` | 0 | 无增强 NCFM 基线 × 3seed（先补训 `ConvNet_epoch20.pt` embedder） | running |
| `hdbnat_q_gpu1` | 1 | HDBSCAN-natural CAPM random 匹配 3λ × 3seed | running |

2026-08-21 新增实验与代码：

- `ncfm_noaug`（注册于 `method/ncfm.py`，配置 `config/methods/ncfm_noaug.yaml`）：
  蒸馏 `dsa: false` 且评测 `augment_train: false`（评测增强复用 config 的 dsa 开关，
  dsa=false 时 augment_train 必须为 false，否则 utils/evaluate.py 报错）。
  NCFM 的 embedder checkpoint `ConvNet_epoch20.pt` 此前从未训练（base_q_gpu1 的 ncfm
  也会用到），由 `train_checkpoint_pool.py --config config/methods/ncfm.yaml --archs ConvNet` 补齐。
- `cluster_method="hdbscan_natural"`（`utils/capm_targets.py::_hdbscan_natural_centers`）：
  单次 HDBSCAN（PCA→16 维、eom 选择、min_cluster_size=25、min_samples=5），簇数不设目标、
  出几个算几个；噪声并入最近质心，全噪声时回退为每类单簇。每类簇数可变，prototype/weights/
  medoids 以变长 list 存储（kmeans/hdbscan 仍是定长 tensor）；`init=medoid` 与该模式不兼容
  （`method/capm.py` 已加明确报错）。实测 CIFAR-10 该特征空间每类仅 1-3 个自然簇。
- 配置 `config/methods/capm_cifar10_ipc10_hdbscan_natural.yaml`：`prototype_matching: random`
  （均匀随机分配合成图到质心、可重复、无每质心配额），缓存无 {seed}（聚类确定性、跨 seed 共享）。
  队列 `GPU=1 QUEUE_GROUPS="lambda5:random lambda1:random lambda02:random"
  CONFIG=...hdbscan_natural.yaml MTAG_PREFIX=hdbnat LOG_ROOT=.../hdbnat_3seed PARALLEL=2
  bash scripts/run_capm_hdbscan_queue.sh`。

2026-08-19 缓存与利用率修复：HDBSCAN 原型缓存文件原按 seed 分文件（签名里 kmeans_seed=0 已统一），
导致每 seed 重算 ~25min CPU 聚类、GPU 空转。已 cp seed42 缓存到 seed43/44 文件名（key 相同可直接命中），
dsapool_hdbscan 配置的 cache_path 去掉 {seed}。蒸馏阶段单任务 GPU util 仅 12-33%、显存 ~2.6GB，
两个队列脚本（run_capm_hdbscan_queue.sh / run_real_upper_3seed.sh）新增 PARALLEL=2：组内 seed 分两 lane
同卡并发，util 提升到 57-86%。单 seed 失败不再中止队列（run_one/run_seed 容错继续）。

2026-08-19 NaN 事故与修复：`dm_pool_oracle_centroid` 此前不钳制合成图，seed44 两个跑在
~1e4 步梯度尖刺致 NaN。修复：`dataset_info` 现携带 mean/std（`dataset/data.py`、
`run_method.py`），`DMPoolOracleCentroid` 每步把合成图钳回合法归一化区间（与 CAPM 一致），
并非有限损失步跳过。失败日志已归档为 `*.nan_failed`，重跑使用修复后代码。

`dm_pool_oracle_centroid_conv`：单视角 pool = ConvNet3IN-epoch200（评测架构本身，
`target_archs_official`），配置 `config/methods/dm_pool_oracle_centroid_conv.yaml`，
脚本 `run_pool_oracle_centroid_3seed.sh` 新增 `CONFIG`/`NAME` 环境变量支持变体。

Completed experiment workers:

| tmux session | GPU | Jobs | Status |
| --- | ---: | --- | --- |
| `cadm_w_dm_gpu0` | 0 | `dm:42 dm:43 dm:44` | complete |
| `cadm_w_random_gpu0` | 0 | `random:42 random:43 random:44` | complete |
| `cadm_w_capm_l100_gpu0` | 0 | `capm_l100:42 capm_l100:43 capm_l100:44` | complete |
| `cadm_w_capm_l025_gpu1` | 1 | `capm_l025:42 capm_l025:43 capm_l025:44` | complete |
| `cadm_w_capm_l001_gpu1` | 1 | `capm_l001:42 capm_l001:43 capm_l001:44` | complete |
| `dm_oracle_l100_seed43` | 0 | `dm_oracle_centroid_l100:43` | complete |
| `dm_oracle_l100_seed44` | 1 | `dm_oracle_centroid_l100:44` | complete |

Bridge:

| tmux session | Purpose |
| --- | --- |
| `lark_codex_bridge` | Lark IM to Codex bridge |

Workers were restarted with cache enabled at 2026-08-17T14:53:34Z.

At snapshot time, one separate CAPM exploratory run was observed on GPU0:

```text
cifar10_ipc10_capm_dmfirst_l100_epochlinear_seed44
```

This is not part of the main completed DM/random/CAPM ratio table below.

Completed result:

| Method | Seed 42 | Seed 43 | Seed 44 | Mean | Sample Std |
| --- | ---: | ---: | ---: | ---: | ---: |
| `random` | 26.61 | 27.60 | 25.27 | 26.49 | 1.17 |
| `dm` | 48.24 | 49.99 | 49.54 | 49.26 | 0.91 |
| `capm_dmfirst_l100_bal` | 48.02 | 49.47 | 48.49 | 48.66 | 0.74 |
| `dm_oracle_centroid_l100` | 49.24 | 50.06 | 49.71 | 49.67 | 0.41 |

（2026-08-19：`capm_dmfirst_l025_bal` 49.03±0.96、`capm_dmfirst_l001_bal` 49.26±0.84 及 λ=2 全部产物/日志/飞书表行已按用户要求删除，此处仅留历史备注。）

## Logs And Artifacts

Main log directory:

```bash
/root/autodl-tmp/CADM_logs/pipeline_3seed
```

Worker logs:

```bash
/root/autodl-tmp/CADM_logs/pipeline_3seed/worker_dm_gpu0.log
/root/autodl-tmp/CADM_logs/pipeline_3seed/worker_random_gpu0.log
/root/autodl-tmp/CADM_logs/pipeline_3seed/worker_capm_l100_gpu0.log
```

（worker_capm_l025/l001 日志已随旧 λ 结果一并删除。）

Per-run eval JSONs will be written as:

```text
/root/autodl-tmp/CADM_logs/pipeline_3seed/<method_or_run>_seed<seed>_ConvNet3IN_eval.json
```

Artifacts:

```bash
/root/autodl-tmp/CADM_results
/root/autodl-tmp/CADM_checkpoints/distill
```

Runtime symlinks inside repo:

```bash
capm/checkpoints -> /root/autodl-tmp/CADM_checkpoints
capm/logs       -> /root/autodl-tmp/CADM_logs
capm/results    -> /root/autodl-tmp/CADM_results
```

## Code Entry Points

Current pipeline:

- `scripts/run_current_pipeline_3seed.sh`
- `scripts/run_method.py`
- `scripts/run_capm.py`
- `scripts/evaluate_synthetic.py`
- `scripts/materialize_selector_artifact.py`

Method implementations:

- CAPM: `method/capm.py`
- DM: `method/distribution_matching.py`
- random selector: `method/coreset_baselines.py`

Important support code:

- CAPM losses: `loss/capm.py`
- CAPM target/prototype cache: `utils/capm_targets.py`
- official DiffAugment: `utils/diffaugment.py`
- eval loop: `utils/evaluate.py`

Cache implementation:

- `method/common.py::real_batch_per_class(..., device=...)`
- `method/capm.py` passes `self.device`.
- `method/distribution_matching.py` passes `self.device`.
- `utils/evaluate.py::train_net(..., test_interval=...)` supports final-only synthetic evaluation.

## CAPM Design

Current CAPM loss:

```text
L_total = L_DM + lambda_np * L_NP_balanced
```

DM term:

- Fresh random frozen ConvNet every iteration.
- Current model config: `ConvNet3IN`.
- Class-wise mean matching in raw random ConvNet feature space.
- Official DiffAugment is enabled.
- `loss_reduction: sum`.
- `batch_real_per_class: 256`.
- `ipc: 10`.

NP/prototype term:

- Teacher pool: `ConvNet3`, `VGG11`, `ResNet18`, `MobileNetV2`, `ViTTiny`, `MLPMixerS`.
- Checkpoints: epochs `20, 40, ..., 200`.
- Synthetic features are standardized by each teacher view's real-data feature mean/std.
- Prototype distance is feature-dimension normalized.
- Matching mode: `greedy`.

Balanced NP:

```text
L_NP_balanced =
  cap_multiplier * EMA(L_DM) * tanh(L_NP_raw / (cap_multiplier * EMA(L_NP_raw) + eps))
```

Current balance config:

```yaml
np_balance:
  enabled: true
  mode: ema_tanh
  ema_decay: 0.99
  cap_multiplier: 3.0
  eps: 1.0e-8
```

Logging detail:

- `l_np_raw`: raw normalized prototype loss.
- `l_np`: balanced auxiliary loss before multiplying by `lambda_np`.
- Actual auxiliary contribution is `lambda_np * l_np`.

## Cleanup State

Already cleaned:

- old CAPM / all_baselines / oracle logs
- old distill checkpoints and result artifacts
- Python `__pycache__`
- `.pytest_cache`
- temporary failed partial pipeline outputs

Preserved:

- official teacher checkpoints
- official target checkpoints
- CAPM prototype cache directory
- active pipeline logs/checkpoints/results
- Lark bridge logs/state

Do not delete while experiments are running:

```bash
/root/autodl-tmp/CADM_logs/pipeline_3seed
/root/autodl-tmp/CADM_results
/root/autodl-tmp/CADM_checkpoints/distill
/root/autodl-tmp/CADM_logs/lark_codex_bridge
```

Do not delete official assets:

```bash
/root/autodl-tmp/CADM_checkpoints/embedders_official
/root/autodl-tmp/CADM_checkpoints/target_archs_official
/root/autodl-tmp/CADM_checkpoints/cache
```

## Monitoring Commands

Processes:

```bash
ps -eo pid,ppid,pgid,sid,stat,etime,%cpu,%mem,cmd | grep -E 'run_current_pipeline_3seed|run_capm|run_method|evaluate_synthetic|lark_codex_bridge' | grep -v grep
```

tmux:

```bash
tmux ls | grep -E 'cadm_w_|lark_codex_bridge'
```

GPU:

```bash
nvidia-smi
```

Logs:

```bash
tail -n 80 /root/autodl-tmp/CADM_logs/pipeline_3seed/worker_dm_gpu0.log
tail -n 80 /root/autodl-tmp/CADM_logs/pipeline_3seed/worker_random_gpu0.log
tail -n 80 /root/autodl-tmp/CADM_logs/pipeline_3seed/worker_capm_l100_gpu0.log
```

Eval JSONs:

```bash
find /root/autodl-tmp/CADM_logs/pipeline_3seed -maxdepth 1 -name '*_eval.json' -printf '%TY-%Tm-%Td %TH:%TM:%TS %p %s bytes\n' | sort
```

## Aggregation

After all three seeds finish, aggregate each method over seeds `42,43,44`.

Expected eval JSON fields:

```json
{
  "accs": {"ConvNet3IN": ...},
  "repeat_accs": {"ConvNet3IN": [single_value]}
}
```

For each method, use one scalar per seed. Report mean and std across the three seed-level scalar accuracies.

## Lark Bridge

Script:

```bash
/root/CADM/capm/scripts/lark_codex_bridge.py
```

State/log:

```bash
/root/autodl-tmp/CADM_logs/lark_codex_bridge/state.json
/root/autodl-tmp/CADM_logs/lark_codex_bridge/bridge.log
```

Current behavior:

- Prefix is empty, so messages can be natural text.
- `/new` starts a new Codex thread.
- `status` returns bridge status.
- Requests are sequential.
- Allowed sender defaults to `ou_f42e500fcde36d9c0283f181a549ec48`.

Do not `kill -9` the Lark event consumer. Use SIGTERM if it must be stopped.
