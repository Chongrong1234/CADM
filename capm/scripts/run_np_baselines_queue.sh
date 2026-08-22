#!/usr/bin/env bash
set -euo pipefail

# +NP baseline queue: distill baselines with the plug-and-play NP regularizer
# (default: HDBSCAN prototypes + random matching, lambda=1) x 3 seeds, then
# ConvNet3IN 1000-epoch eval. Waits for prerequisite tmux sessions first.
# Artifacts go to results_np/ so baseline results stay untouched.
#   tmux new -d -s np_q_gpu0 'cd /root/CADM/capm && GPU=0 WAIT="base_follow_gpu0" METHODS="dm dsa dc" bash scripts/run_np_baselines_queue.sh'

GPU="${GPU:-0}"
WAIT="${WAIT:-}"
METHODS="${METHODS:-dm dsa dc}"
SEEDS="${SEEDS:-42 43 44}"
ARCH="${ARCH:-ConvNet3IN}"
NP_CONFIG="${NP_CONFIG:-config/np_hdbscan_random.yaml}"
RESULTS_DIR="${RESULTS_DIR:-results_np}"
LOG_ROOT="${LOG_ROOT:-/root/autodl-tmp/CADM_logs/np_baselines_3seed}"
PARALLEL="${PARALLEL:-2}"

export PYTHONUNBUFFERED=1
mkdir -p "${LOG_ROOT}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."

timestamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }

run_one() {
  local method="$1" seed="$2"
  local log_file="${LOG_ROOT}/${method}_seed${seed}.log"
  local eval_json="${LOG_ROOT}/${method}_seed${seed}_${ARCH}_eval.json"
  local artifact="${RESULTS_DIR}/${method}/CIFAR10_ipc10_seed${seed}/artifact.pt"
  if [ -f "${eval_json}" ]; then
    echo "[$(timestamp)] skip ${method}+np seed=${seed}: eval exists"
    return 0
  fi
  {
    echo "[$(timestamp)] start method=${method}+np seed=${seed} gpu=${GPU} np=${NP_CONFIG}"
    CUDA_VISIBLE_DEVICES="${GPU}" python -u scripts/run_method.py \
      --method "${method}" \
      --np "${NP_CONFIG}" \
      --override "seed=${seed}" \
      --override "paths.results_dir=${RESULTS_DIR}" \
      --device cuda
    echo "[$(timestamp)] evaluate method=${method}+np seed=${seed}"
    CUDA_VISIBLE_DEVICES="${GPU}" python -u scripts/evaluate_synthetic.py \
      --config "config/methods/${method}.yaml" \
      --syn "${artifact}" \
      --archs "${ARCH}" \
      --repeats 1 \
      --seed "${seed}" \
      --json-path "${eval_json}" \
      --device cuda
    echo "[$(timestamp)] done method=${method}+np seed=${seed}"
  } 2>&1 | tee "${log_file}"
}

{
  echo "[$(timestamp)] +np queue gpu=${GPU} methods=${METHODS} seeds=${SEEDS} parallel=${PARALLEL} np=${NP_CONFIG} results=${RESULTS_DIR} waiting for: ${WAIT}"
  for sess in ${WAIT}; do
    while tmux has-session -t "${sess}" 2>/dev/null; do
      sleep 120
    done
    echo "[$(timestamp)] prerequisite finished: ${sess}"
  done

  for method in ${METHODS}; do
    echo "[$(timestamp)] launch method=${method}+np"
    if [ "${PARALLEL}" = "2" ]; then
      seeds_a="$(echo "${SEEDS}" | cut -d' ' -f1-2)"
      seeds_b="$(echo "${SEEDS}" | cut -d' ' -f3-)"
      for seed in ${seeds_a}; do run_one "${method}" "${seed}" || echo "[$(timestamp)] FAILED ${method}+np seed=${seed}"; done &
      if [ -n "${seeds_b}" ]; then
        for seed in ${seeds_b}; do run_one "${method}" "${seed}" || echo "[$(timestamp)] FAILED ${method}+np seed=${seed}"; done &
      fi
      wait
    else
      for seed in ${SEEDS}; do run_one "${method}" "${seed}" || echo "[$(timestamp)] FAILED ${method}+np seed=${seed}"; done
    fi
    echo "[$(timestamp)] finished method=${method}+np"
  done
  echo "[$(timestamp)] +np queue gpu=${GPU} all done"
} 2>&1 | tee -a "${LOG_ROOT}/queue_gpu${GPU}.log"
