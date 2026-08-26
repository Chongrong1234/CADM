#!/bin/bash
# capm_noaug 纯无增强 3seed 队列。用法：
#   CUDA_VISIBLE_DEVICES=0 bash scripts/run_noaug_3seed.sh cafe idm ncfm
# 每个方法并行跑 seeds {42,43,44}，产物与评测：
#   产物   results/<m>/CIFAR10_ipc10_seed<s>/ (artifact.pt + meta.json)
#   日志   $LOGROOT/<m>_seed<s>.log
#   评测   $LOGROOT/<m>_seed<s>_ConvNet3IN_eval.json
# 幂等：meta.json 与 eval json 都在的 seed 自动跳过，可安全重跑。
# 注意显存：每个任务把 CIFAR10 全量类别张量常驻 GPU（约 0.6GB）+ 运行时约 1.6GB，
# 单卡请勿同时超过 9 个任务（昨日 followup 向满卡 GPU0 追加 6 个任务导致全部 OOM）。
set -u
cd /root/CADM/capm_noaug
PY=/root/CADM/capm/.venv/bin/python
# 蒸馏回路是微 kernel + Python 循环主导，单进程 GPU 占用仅个位数；AutoDL 默认
# OMP_NUM_THREADS=32 在多任务并发下把 CPU 小算子放大成线程踩踏（实测当前负载下
# randperm(50000) 慢 14 倍）。每任务限 1 线程对本 workload 更快，不改任何数值。
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
LOGROOT=/root/autodl-tmp/CADM_noaug_logs/3seed
mkdir -p "$LOGROOT"

if [ "$#" -lt 1 ]; then
  echo "usage: CUDA_VISIBLE_DEVICES=<gpu> bash scripts/run_noaug_3seed.sh <method>..." >&2
  exit 2
fi

pids=()
for m in "$@"; do
  c="config/methods/${m}.yaml"
  [ "$m" = "capm" ] && c="config/methods/capm_cifar10_ipc10_hdbscan.yaml"
  for s in 42 43 44; do (
    r="results/$m/CIFAR10_ipc10_seed$s"
    e="$LOGROOT/${m}_seed${s}_ConvNet3IN_eval.json"
    l="$LOGROOT/${m}_seed${s}.log"
    if [ -f "$r/meta.json" ] && [ -f "$e" ]; then
      echo "[skip] $m seed$s" | tee "$l"
    else
      echo "[start] $m seed$s $(date -Is)" | tee "$l"
      "$PY" -u scripts/run_method.py --method "$m" --config "$c" --device cuda \
        --override seed=$s 2>&1 | tee -a "$l"
      [ ! -f "$r/artifact.pt" ] || "$PY" -u scripts/evaluate_synthetic.py \
        --config "$c" --syn "$r/artifact.pt" --archs ConvNet3IN --device cuda \
        --seed $s --json-path "$e" 2>&1 | tee -a "$l"
      echo "[done] $m seed$s $(date -Is)" | tee -a "$l"
    fi
  ) & pids+=($!); done
done
wait "${pids[@]}"
echo "[queue-complete] $* $(date -Is)" | tee -a "$LOGROOT/queue_complete.log"
