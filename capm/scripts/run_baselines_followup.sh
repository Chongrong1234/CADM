#!/usr/bin/env bash
set -euo pipefail

# Follow-up baseline worker: waits for prerequisite tmux sessions, then picks
# up remaining baseline methods (default: reverse of the main gpu1 queue) so
# an idle GPU keeps draining the 3-seed baseline list. Double guards against
# duplicating the main queue:
#   1. skip a (method, seed) whose eval json already exists;
#   2. skip a method while another run_method.py process for it is alive.
#   tmux new -d -s base_follow_gpu0 'cd /root/CADM/capm && GPU=0 WAIT="ncfm_noaug_q_gpu0 ncfm_fix_s43" bash scripts/run_baselines_followup.sh'

GPU="${GPU:-0}"
WAIT="${WAIT:-}"
METHODS="${METHODS:-idc kcenter optical ncfm dance dsdm iid}"
SEEDS="${SEEDS:-42 43 44}"
ARCH="${ARCH:-ConvNet3IN}"
LOG_ROOT="${LOG_ROOT:-/root/autodl-tmp/CADM_logs/baselines_3seed}"
PARALLEL="${PARALLEL:-2}"

export PYTHONUNBUFFERED=1
mkdir -p "${LOG_ROOT}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."

timestamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }

method_done() {
  local method="$1" seed
  for seed in ${SEEDS}; do
    [ -f "${LOG_ROOT}/${method}_seed${seed}_${ARCH}_eval.json" ] || return 1
  done
  return 0
}

method_running() {
  # Trailing space after the method name keeps "ncfm" from matching "ncfm_noaug".
  pgrep -f "run_method\.py --method $1 " >/dev/null 2>&1
}

run_one() {
  local method="$1" seed="$2"
  local log_file="${LOG_ROOT}/${method}_seed${seed}.log"
  local eval_json="${LOG_ROOT}/${method}_seed${seed}_${ARCH}_eval.json"
  local artifact="results/${method}/CIFAR10_ipc10_seed${seed}/artifact.pt"
  if [ -f "${eval_json}" ]; then
    echo "[$(timestamp)] skip ${method} seed=${seed}: eval exists"
    return 0
  fi
  {
    echo "[$(timestamp)] start method=${method} seed=${seed} gpu=${GPU} (follow-up)"
    CUDA_VISIBLE_DEVICES="${GPU}" python -u scripts/run_method.py \
      --method "${method}" \
      --override "seed=${seed}" \
      --device cuda
    local eval_src="${artifact}"
    if [ "${method}" = "herding" ] || [ "${method}" = "kcenter" ] || [ "${method}" = "random" ]; then
      eval_src="results/${method}/CIFAR10_ipc10_seed${seed}/selected_artifact.pt"
      python -u scripts/materialize_selector_artifact.py \
        --method "${method}" \
        --artifact "${artifact}" \
        --out "${eval_src}" \
        --seed "${seed}"
    fi
    echo "[$(timestamp)] evaluate method=${method} seed=${seed}"
    CUDA_VISIBLE_DEVICES="${GPU}" python -u scripts/evaluate_synthetic.py \
      --config "config/methods/${method}.yaml" \
      --syn "${eval_src}" \
      --archs "${ARCH}" \
      --repeats 1 \
      --seed "${seed}" \
      --json-path "${eval_json}" \
      --device cuda
    echo "[$(timestamp)] done method=${method} seed=${seed}"
  } 2>&1 | tee -a "${log_file}"
}

{
  echo "[$(timestamp)] follow-up baseline queue gpu=${GPU} methods=${METHODS} seeds=${SEEDS} parallel=${PARALLEL} waiting for: ${WAIT}"
  for sess in ${WAIT}; do
    while tmux has-session -t "${sess}" 2>/dev/null; do
      sleep 120
    done
    echo "[$(timestamp)] prerequisite finished: ${sess}"
  done

  for method in ${METHODS}; do
    if method_done "${method}"; then
      echo "[$(timestamp)] skip method=${method}: all evals exist"
      continue
    fi
    if method_running "${method}"; then
      echo "[$(timestamp)] skip method=${method}: already running elsewhere"
      continue
    fi
    echo "[$(timestamp)] launch method=${method}"
    if [ "${PARALLEL}" = "2" ]; then
      seeds_a="$(echo "${SEEDS}" | cut -d' ' -f1-2)"
      seeds_b="$(echo "${SEEDS}" | cut -d' ' -f3-)"
      for seed in ${seeds_a}; do run_one "${method}" "${seed}" || echo "[$(timestamp)] FAILED ${method} seed=${seed}"; done &
      if [ -n "${seeds_b}" ]; then
        for seed in ${seeds_b}; do run_one "${method}" "${seed}" || echo "[$(timestamp)] FAILED ${method} seed=${seed}"; done &
      fi
      wait
    else
      for seed in ${SEEDS}; do run_one "${method}" "${seed}" || echo "[$(timestamp)] FAILED ${method} seed=${seed}"; done
    fi
    echo "[$(timestamp)] finished method=${method}"
  done
  echo "[$(timestamp)] follow-up baseline queue gpu=${GPU} all done"
} 2>&1 | tee -a "${LOG_ROOT}/queue_follow_gpu${GPU}.log"
