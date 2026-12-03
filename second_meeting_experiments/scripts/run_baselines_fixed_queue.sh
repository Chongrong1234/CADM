#!/usr/bin/env bash
set -euo pipefail

# Fixed-official-implementation baseline queue: reruns the methods whose first
# 3-seed pass deviated from the official implementation (herding/m3d/iid/idm/
# cafe/cafe_dsa). Artifacts go to RESULTS_DIR (default results_v2) so the
# original results/ tree is untouched; eval jsons go to a separate LOG_ROOT
# (default baselines_fixed_3seed) and are aggregated into new table rows.
#   tmux new -d -s fixed_q_gpu0 'cd /home/dynasty/CADM/capm && GPU=auto WAIT=base_follow_gpu0 METHODS="herding m3d cafe" bash scripts/run_baselines_fixed_queue.sh'
#   tmux new -d -s fixed_q_gpu1 'cd /home/dynasty/CADM/capm && GPU=auto WAIT=base_q_gpu1 METHODS="iid idm cafe_dsa" bash scripts/run_baselines_fixed_queue.sh'

GPU="${GPU:-0}"
WAIT="${WAIT:-}"
METHODS="${METHODS:-herding m3d cafe iid idm cafe_dsa}"
SEEDS="${SEEDS:-42 43 44}"
ARCH="${ARCH:-ConvNet3IN}"
RESULTS_DIR="${RESULTS_DIR:-results_v2}"
LOG_ROOT="${LOG_ROOT:-/home/dynasty/CADM_logs/baselines_fixed_3seed}"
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
  # Trailing space after the method name keeps prefix matches (e.g. "ncfm") exact.
  pgrep -f "run_method\.py --method $1 " >/dev/null 2>&1
}

run_one() {
  local method="$1" seed="$2"
  local log_file="${LOG_ROOT}/${method}_seed${seed}.log"
  local eval_json="${LOG_ROOT}/${method}_seed${seed}_${ARCH}_eval.json"
  local artifact="${RESULTS_DIR}/${method}/CIFAR10_ipc10_seed${seed}/artifact.pt"
  if [ -f "${eval_json}" ]; then
    echo "[$(timestamp)] skip ${method} seed=${seed}: eval exists"
    return 0
  fi
  {
    echo "[$(timestamp)] start method=${method} seed=${seed} gpu=${GPU} results_dir=${RESULTS_DIR} (fixed)"
    ok=1
    CUDA_VISIBLE_DEVICES="${GPU}" python -u scripts/run_method.py \
      --method "${method}" \
      --override "seed=${seed}" \
      --override "paths.results_dir=${RESULTS_DIR}" \
      --device cuda || ok=0
    local eval_src="${artifact}"
    if [ "${ok}" = "1" ] && { [ "${method}" = "herding" ] || [ "${method}" = "kcenter" ] || [ "${method}" = "random" ]; }; then
      eval_src="${RESULTS_DIR}/${method}/CIFAR10_ipc10_seed${seed}/selected_artifact.pt"
      python -u scripts/materialize_selector_artifact.py \
        --method "${method}" \
        --artifact "${artifact}" \
        --out "${eval_src}" \
        --seed "${seed}" || ok=0
    fi
    if [ "${ok}" = "1" ]; then
      echo "[$(timestamp)] evaluate method=${method} seed=${seed}"
      CUDA_VISIBLE_DEVICES="${GPU}" python -u scripts/evaluate_synthetic.py \
        --config "config/methods/${method}.yaml" \
        --syn "${eval_src}" \
        --archs "${ARCH}" \
        --repeats 1 \
        --seed "${seed}" \
        --json-path "${eval_json}" \
        --device cuda || ok=0
    fi
    if [ "${ok}" = "1" ]; then
      echo "[$(timestamp)] done method=${method} seed=${seed}"
    else
      echo "[$(timestamp)] STEP_FAILED method=${method} seed=${seed}"
    fi
    [ "${ok}" = "1" ]
  } 2>&1 | tee -a "${log_file}"
}

{
  echo "[$(timestamp)] fixed baseline queue gpu=${GPU} methods=${METHODS} seeds=${SEEDS} parallel=${PARALLEL} results_dir=${RESULTS_DIR} waiting for: ${WAIT}"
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
  echo "[$(timestamp)] fixed baseline queue gpu=${GPU} all done"
} 2>&1 | tee -a "${LOG_ROOT}/queue_fixed_gpu${GPU}.log"
