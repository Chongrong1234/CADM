#!/usr/bin/env bash
set -euo pipefail

# Official-baseline queue: each registered baseline x 3 pipeline seeds, with
# ConvNet3IN 1000-epoch eval (repeats=1). PARALLEL=2 runs two methods
# concurrently on the same GPU.
#   tmux new -d -s base_q_gpu0 'cd /root/CADM/capm && GPU=0 METHODS="dc dsa dcc dsac cafe cafe_dsa wmdd m3d herding" bash scripts/run_baselines_queue.sh'
#   tmux new -d -s base_q_gpu1 'cd /root/CADM/capm && GPU=1 METHODS="datadam idm iid dsdm dance ncfm optical kcenter" bash scripts/run_baselines_queue.sh'

GPU="${GPU:-0}"
WAIT="${WAIT:-}"
METHODS="${METHODS:-dm}"
SEEDS="${SEEDS:-42 43 44}"
ARCH="${ARCH:-ConvNet3IN}"
LOG_ROOT="${LOG_ROOT:-/root/autodl-tmp/CADM_logs/baselines_3seed}"
PARALLEL="${PARALLEL:-2}"

export PYTHONUNBUFFERED=1
mkdir -p "${LOG_ROOT}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."

timestamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }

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
    echo "[$(timestamp)] start method=${method} seed=${seed} gpu=${GPU}"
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
  } 2>&1 | tee "${log_file}"
}

{
  echo "[$(timestamp)] baseline queue gpu=${GPU} methods=${METHODS} seeds=${SEEDS} parallel=${PARALLEL} waiting for: ${WAIT}"
  for sess in ${WAIT}; do
    while tmux has-session -t "${sess}" 2>/dev/null; do
      sleep 120
    done
    echo "[$(timestamp)] prerequisite finished: ${sess}"
  done

  for method in ${METHODS}; do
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
  echo "[$(timestamp)] baseline queue gpu=${GPU} all done"
} 2>&1 | tee -a "${LOG_ROOT}/queue_gpu${GPU}.log"
