#!/usr/bin/env bash
set -euo pipefail

# Start lambda=0.2 on the first GPU released by the lambda=5/1 groups.
# The watcher never touches an existing session or artifact.
SESSION_L500="${SESSION_L500:-qwen_formal_l500_20261121}"
SESSION_L100="${SESSION_L100:-qwen_formal_l100_20261121}"
SESSION_L020="${SESSION_L020:-qwen_formal_l020_20261121}"
GPU_L020="${GPU_L020:-0}"

while tmux has-session -t "${SESSION_L500}" 2>/dev/null && \
      tmux has-session -t "${SESSION_L100}" 2>/dev/null; do
  sleep 60
done

if tmux has-session -t "${SESSION_L020}" 2>/dev/null; then
  echo "[qwen-watch] ${SESSION_L020} already exists; leaving it untouched"
  exit 0
fi

if ! tmux has-session -t "${SESSION_L500}" 2>/dev/null; then
  GPU_L020=0
else
  GPU_L020=1
fi

mkdir -p "${LOG_ROOT}" "${RESULTS_ROOT}" "${QWEN_TMPDIR}"
mkdir -p "${LOG_ROOT}/l020"
tmux new-session -d -s "${SESSION_L020}"
tmux send-keys -t "${SESSION_L020}" \
  "cd '${CADM_ROOT}/capm' && export ALLOW_FORMAL_QWEN=1 QUEUE_GROUP=lambda02 GPU=${GPU_L020} CADM_PYTHON='${CADM_PYTHON}' CONFIG='${CONFIG}' LOG_ROOT='${LOG_ROOT}/l020' RESULTS_ROOT='${RESULTS_ROOT}' QWEN_CENTROID_CACHE='${QWEN_CENTROID_CACHE}' QWEN_PARITY_GATE='${QWEN_PARITY_GATE}' QWEN_PREFLIGHT_DIAGNOSTICS='${QWEN_PREFLIGHT_DIAGNOSTICS}' QWEN_SHORT_RUN_GATE='${QWEN_SHORT_RUN_GATE}' QWEN_TMPDIR='${QWEN_TMPDIR}/l020'; bash scripts/run_qwen_oracle_3seed.sh > '${LOG_ROOT}/l020/queue.log' 2>&1" C-m
echo "[qwen-watch] started ${SESSION_L020} on GPU ${GPU_L020}"
