# DM + Qwen Oracle 正式启动清单

本文档只描述正式队列的启动方式；当前没有正式结果，不应写入 baseline 结果表。

## 已验证输入

- 机器：`gpu-server-1`，当前使用 GPU0（RTX 3090）。
- 解释器：`/mnt/data2/dynasty/envs/cadm_qwen_py312/bin/python`。
- 代码副本：`/mnt/data2/work/wangchao/CADM_qwen_preflight_20261118/capm`。
- 已通过 parity、short-run 和 provenance gate 的共享 cache：
  `/mnt/data2/work/wangchao/CADM_qwen_preflight_20261118/cache/CIFAR10_qwen3vl_embedding8b_test_centroids_v3b.pt`。
- 该 SSH 用户不能写 `/mnt/data2/dynasty/CADM_checkpoints/cache`；不要覆盖旧 `v1`。

## 启动前环境

结果和日志必须使用当前用户可写目录：

```bash
export CADM_ROOT=/mnt/data2/work/wangchao/CADM_qwen_preflight_20261118
export QWEN_CENTROID_CACHE="$CADM_ROOT/cache/CIFAR10_qwen3vl_embedding8b_test_centroids_v3b.pt"
export RESULTS_ROOT="$CADM_ROOT/formal_results"
export LOG_ROOT="$CADM_ROOT/formal_logs"
export QWEN_TMPDIR="$CADM_ROOT/tmp/formal"
export QWEN_PARITY_GATE="$CADM_ROOT/preflight_logs/qwen_adapter_parity_v3b.json"
export QWEN_PREFLIGHT_DIAGNOSTICS="$CADM_ROOT/preflight_results/dm_qwen_vl_oracle_centroid/qwen_oracle_short100_v3b_CIFAR10_ipc10_seed42/diagnostics.json"
export QWEN_SHORT_RUN_GATE="$CADM_ROOT/preflight_logs/qwen_short_run_gate_v3b.json"
```

## 队列划分

每个 tmux session 运行一个 λ group，脚本内部顺序执行 seeds `42 43 44`：

```bash
cd "$CADM_ROOT/capm"
ALLOW_FORMAL_QWEN=1 QUEUE_GROUP=lambda5  GPU=0 \
  LOG_ROOT="$LOG_ROOT" RESULTS_ROOT="$RESULTS_ROOT" \
  QWEN_CENTROID_CACHE="$QWEN_CENTROID_CACHE" QWEN_TMPDIR="$QWEN_TMPDIR" \
  QWEN_PARITY_GATE="$QWEN_PARITY_GATE" \
  QWEN_PREFLIGHT_DIAGNOSTICS="$QWEN_PREFLIGHT_DIAGNOSTICS" \
  QWEN_SHORT_RUN_GATE="$QWEN_SHORT_RUN_GATE" \
  bash scripts/run_qwen_oracle_3seed.sh
```

将 `QUEUE_GROUP` 分别改为 `lambda1`、`lambda02`，并为每个 group 使用独立 tmux
session。脚本会把产物写入 `qwen_oracle_l500/l100/l020_*_CIFAR10_ipc10_seed*`，
不会发生 λ/seed 覆盖。

本次实际运行还启动了 `qwen_formal_watcher_20261121`，它会在 `lambda5` 或 `lambda1`
任一 session 结束后自动选择释放的 GPU 启动 `lambda02`。

## 运行约束

- 必须在 tmux 中运行；脚本会在首个任务前重新验证 cache 和全部 gate。
- 不要删除旧 cache、预检日志或正式结果。
- 按约 318 秒/100 步的预检速度估算，单个 λ/seed 的 20,000 步约 17.7 小时；
  这是资源估算，不是正式结果。
- 完成后只聚合 `ConvNet3IN`、每 seed `repeats=1` 的评测 JSON，并将 Oracle 结果单独记录。
