#!/bin/bash
# noaug 跨架构（ResNet50）对照实验队列：
#   A) capm λ=1 + initialization.target_arch=ResNet50（目标架构 cluster 初始化）
#      3seed 蒸馏 → results_r50init/capm/CIFAR10_ipc10_seed{42,43,44}/
#      蒸馏完成后各 seed 做 ResNet50 评测
#   B) 已有 dm / capm(ConvNet3IN init) 3seed 产物直接做 ResNet50 评测（GPU1 先行）
# 评测 JSON：$LOGROOT/{capm_r50init,dm,capm}_seed{s}_ResNet50_eval.json
# 幂等：meta.json / eval json 已存在的步骤自动跳过，可安全重跑。
set -u
cd /root/CADM/capm_noaug
PY=/root/CADM/capm/.venv/bin/python
# 同 run_noaug_3seed.sh：蒸馏回路是微 kernel + Python 循环主导，限 1 线程避免踩踏。
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
LOGROOT=/root/autodl-tmp/CADM_noaug_logs/r50xarch
mkdir -p "$LOGROOT"
CAPM_CFG=config/methods/capm_cifar10_ipc10_hdbscan.yaml
DM_CFG=config/methods/dm.yaml
CACHE=checkpoints/cache/CIFAR10_init_ResNet50_epoch200_hdbscan_v1.pt

eval_syn() { # tag config syn_path seed
  local tag="$1" cfg="$2" syn="$3" s="$4"
  local e="$LOGROOT/${tag}_seed${s}_ResNet50_eval.json"
  if [ -f "$e" ]; then
    echo "[skip] eval $tag seed$s" | tee -a "$LOGROOT/queue.log"
  else
    echo "[start] eval $tag seed$s $(date -Is)" | tee -a "$LOGROOT/queue.log"
    "$PY" -u scripts/evaluate_synthetic.py --config "$cfg" --syn "$syn" \
      --archs ResNet50 --device cuda --seed "$s" --json-path "$e" \
      >> "$LOGROOT/${tag}_seed${s}_eval.log" 2>&1 \
      && echo "[done] eval $tag seed$s $(date -Is)" | tee -a "$LOGROOT/queue.log" \
      || echo "[FAIL] eval $tag seed$s $(date -Is)" | tee -a "$LOGROOT/queue.log"
  fi
}

distill_capm_r50init() { # seed gpu
  local s="$1" gpu="$2"
  local r="results_r50init/capm/CIFAR10_ipc10_seed$s"
  local l="$LOGROOT/capm_r50init_seed$s.log"
  if [ -f "$r/meta.json" ]; then
    echo "[skip] distill capm_r50init seed$s" | tee -a "$LOGROOT/queue.log"
  else
    echo "[start] distill capm_r50init seed$s gpu$gpu $(date -Is)" | tee -a "$LOGROOT/queue.log"
    CUDA_VISIBLE_DEVICES="$gpu" "$PY" -u scripts/run_method.py --method capm \
      --config "$CAPM_CFG" --device cuda \
      --override seed="$s" \
      --override initialization.target_arch=ResNet50 \
      --override paths.results_dir=results_r50init \
      >> "$l" 2>&1 \
      && echo "[done] distill capm_r50init seed$s $(date -Is)" | tee -a "$LOGROOT/queue.log" \
      || { echo "[FAIL] distill capm_r50init seed$s $(date -Is)" | tee -a "$LOGROOT/queue.log"; return 1; }
  fi
  CUDA_VISIBLE_DEVICES="$gpu" eval_syn capm_r50init "$CAPM_CFG" "$r/artifact.pt" "$s"
}

# --- B: 已有产物的 ResNet50 评测，GPU1 立即并行跑 ---
(
  for s in 42 43 44; do
    CUDA_VISIBLE_DEVICES=1 eval_syn dm "$DM_CFG" "results/dm/CIFAR10_ipc10_seed$s/artifact.pt" "$s"
    CUDA_VISIBLE_DEVICES=1 eval_syn capm "$CAPM_CFG" "results/capm/CIFAR10_ipc10_seed$s/artifact.pt" "$s"
  done
) &

# --- A: capm r50init 蒸馏。seed42 先跑（首次计算 ResNet50 init 聚类缓存），
#        缓存落盘后再并 seed43(GPU0) / seed44(GPU1)，避免 flock 空等占卡 ---
distill_capm_r50init 42 0 &
p42=$!
(
  while [ ! -f "$CACHE" ]; do sleep 60; done
  echo "[cache] $(date -Is) $CACHE ready, launching seed43/44" | tee -a "$LOGROOT/queue.log"
  distill_capm_r50init 43 0 & p43=$!
  distill_capm_r50init 44 1 & p44=$!
  wait "$p43" "$p44"
) &
p_rest=$!

wait "$p42" "$p_rest"
wait
echo "[queue-complete] r50xarch $(date -Is)" | tee -a "$LOGROOT/queue.log"
