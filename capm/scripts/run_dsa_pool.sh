#!/usr/bin/env bash
set -euo pipefail

# Retrain the 6-architecture embedding pool with DSA augmentation (200 epochs,
# same checkpoint grid), saved to checkpoints/embedders_dsa/. Waits for the
# listed tmux sessions before occupying the GPU.
#   tmux new -d -s dsa_pool_q 'cd /root/CADM/capm && GPU=0 WAIT="real_upper_q" bash scripts/run_dsa_pool.sh'

GPU="${GPU:-0}"
WAIT="${WAIT:-}"
CONFIG="${CONFIG:-config/methods/capm_cifar10_ipc10.yaml}"
CKPT_DIR="${CKPT_DIR:-checkpoints/embedders_dsa}"
LOG_ROOT="${LOG_ROOT:-/root/autodl-tmp/CADM_logs/dsa_pool}"

export PYTHONUNBUFFERED=1
mkdir -p "${LOG_ROOT}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."

{
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] dsa-pool queue gpu=${GPU} ckpt_dir=${CKPT_DIR} waiting for: ${WAIT}"
  for sess in ${WAIT}; do
    while tmux has-session -t "${sess}" 2>/dev/null; do
      sleep 120
    done
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] prerequisite finished: ${sess}"
  done
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] start dsa pool training gpu=${GPU}"
  CUDA_VISIBLE_DEVICES="${GPU}" python -u scripts/train_checkpoint_pool.py \
    --config "${CONFIG}" \
    --archs all \
    --dsa \
    --ckpt-dir "${CKPT_DIR}" \
    --device cuda
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] dsa pool training done gpu=${GPU}"
} 2>&1 | tee -a "${LOG_ROOT}/train_gpu${GPU}.log"
