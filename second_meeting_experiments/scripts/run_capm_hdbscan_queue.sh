#!/usr/bin/env bash
set -euo pipefail

# HDBSCAN CAPM main experiment queue: 2 matchings x 3 lambdas, 3 seeds each.
# Waits for the listed tmux sessions to finish before occupying the GPU.
# Usage:
#   tmux new -d -s hdbscan_q_gpu0 'cd /home/dynasty/CADM/capm && GPU=auto WAIT="pool_conv_l5 pool_conv_l02 capm_greedy_l500" QUEUE_GROUPS="lambda5:random lambda1:random lambda5:greedy" bash scripts/run_capm_hdbscan_queue.sh'
#   tmux new -d -s hdbscan_q_gpu1 'cd /home/dynasty/CADM/capm && GPU=auto WAIT="pool_conv_l1 capm_greedy_l020" QUEUE_GROUPS="lambda1:greedy lambda02:greedy lambda02:random" bash scripts/run_capm_hdbscan_queue.sh'

GPU="${GPU:-0}"
WAIT="${WAIT:-}"
QUEUE_GROUPS="${QUEUE_GROUPS:-lambda1:random}"
SEEDS="${SEEDS:-42 43 44}"
CONFIG="${CONFIG:-config/methods/capm_cifar10_ipc10_hdbscan.yaml}"
MTAG_PREFIX="${MTAG_PREFIX:-hdbscan}"
LOG_ROOT="${LOG_ROOT:-/home/dynasty/CADM_logs/hdbscan_3seed}"
QUEUE_LOG="${LOG_ROOT}/queue_gpu${GPU}.log"
# PARALLEL=2 runs two seeds concurrently on the same GPU (distill uses ~2.6GB
# and 12-33% SM, so two processes fit easily and roughly double throughput).
PARALLEL="${PARALLEL:-1}"

mkdir -p "${LOG_ROOT}"

run_group() {
  local group="$1" matching="$2" seeds="$3"
  local mtag="${MTAG_PREFIX}_${matching}"
  GPU="${GPU}" GROUP="${group}" SEEDS="${seeds}" MATCHING="${matching}" MTAG="${mtag}" \
    CONFIG="${CONFIG}" LOG_ROOT="${LOG_ROOT}" \
    bash scripts/run_capm_nprandom_3seed.sh
}

{
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] queue gpu=${GPU} groups=${QUEUE_GROUPS} seeds=${SEEDS} parallel=${PARALLEL} waiting for: ${WAIT}"
  for sess in ${WAIT}; do
    while tmux has-session -t "${sess}" 2>/dev/null; do
      sleep 120
    done
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] prerequisite finished: ${sess}"
  done

  for item in ${QUEUE_GROUPS}; do
    group="${item%%:*}"
    matching="${item##*:}"
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] launch group=${group} matching=${matching}"
    if [ "${PARALLEL}" = "2" ]; then
      seeds_a="$(echo "${SEEDS}" | cut -d' ' -f1-2)"
      seeds_b="$(echo "${SEEDS}" | cut -d' ' -f3-)"
      run_group "${group}" "${matching}" "${seeds_a}" &
      if [ -n "${seeds_b}" ]; then
        run_group "${group}" "${matching}" "${seeds_b}" &
      fi
      wait
    else
      run_group "${group}" "${matching}" "${SEEDS}" || echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] FAILED group=${group} matching=${matching} (continuing queue)"
    fi
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] finished group=${group} matching=${matching}"
  done
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] queue gpu=${GPU} all done"
} 2>&1 | tee -a "${QUEUE_LOG}"
