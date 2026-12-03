#!/usr/bin/env bash
set -euo pipefail

# Real-data upper bound: train ConvNet3IN on the full real CIFAR-10 train set
# with the exact eval recipe, 3 pipeline seeds. Waits for the listed tmux
# sessions before occupying the GPU.
#   tmux new -d -s real_upper_q 'cd /home/dynasty/CADM/capm && GPU=auto WAIT="hdbscan_q_gpu0" bash scripts/run_real_upper_3seed.sh'

GPU="${GPU:-0}"
WAIT="${WAIT:-}"
SEEDS=(${SEEDS:-42 43 44})
CONFIG="${CONFIG:-config/methods/capm_cifar10_ipc10.yaml}"
ARCH="${ARCH:-ConvNet3IN}"
LOG_ROOT="${LOG_ROOT:-/home/dynasty/CADM_logs/real_upper}"
PARALLEL="${PARALLEL:-1}"

export PYTHONUNBUFFERED=1
mkdir -p "${LOG_ROOT}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."

run_seed() {
  local seed="$1"
  local local_json="${LOG_ROOT}/real_upper_${ARCH}_seed${seed}.json"
  if [ -f "${local_json}" ]; then
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] skip seed=${seed}: ${local_json} exists"
    return 0
  fi
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] start real-upper seed=${seed} gpu=${GPU}"
  CUDA_VISIBLE_DEVICES="${GPU}" python -u scripts/evaluate_real_upper.py \
    --config "${CONFIG}" \
    --archs "${ARCH}" \
    --seed "${seed}" \
    --json-path "${local_json}" \
    --device cuda 2>&1 | tee "${LOG_ROOT}/real_upper_${ARCH}_seed${seed}.log"
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] done real-upper seed=${seed}"
}

{
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] real-upper queue gpu=${GPU} seeds=${SEEDS[*]} parallel=${PARALLEL} waiting for: ${WAIT}"
  for sess in ${WAIT}; do
    while tmux has-session -t "${sess}" 2>/dev/null; do
      sleep 120
    done
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] prerequisite finished: ${sess}"
  done

  if [ "${PARALLEL}" = "2" ]; then
    for seed in "${SEEDS[@]:0:2}"; do run_seed "${seed}" & done
    wait
    for seed in "${SEEDS[@]:2}"; do run_seed "${seed}" & done
    wait
  else
    for seed in "${SEEDS[@]}"; do run_seed "${seed}" || echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] FAILED seed=${seed} (continuing queue)"; done
  fi
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] real-upper queue gpu=${GPU} all done"
} 2>&1 | tee -a "${LOG_ROOT}/queue_gpu${GPU}.log"
