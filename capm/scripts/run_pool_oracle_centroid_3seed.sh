#!/usr/bin/env bash
set -euo pipefail

# Run one lambda configuration over the required seeds 42, 43, 44.
# The caller assigns one script process to a GPU and runs the script inside tmux.
GPU="${GPU:-0}"
GROUP="${GROUP:-lambda1}"
SEEDS=(${SEEDS:-42 43 44})
ARCH="${ARCH:-ConvNet3IN}"
LOG_ROOT="${LOG_ROOT:-/root/autodl-tmp/CADM_logs/pool_oracle_centroid}"
RESULT_ROOT="${RESULT_ROOT:-results/dm_pool_oracle_centroid}"
CONFIG="${CONFIG:-config/methods/dm_pool_oracle_centroid.yaml}"
NAME="${NAME:-dm_pool_oracle_centroid}"

case "${GROUP}" in
  lambda5)
    LAMBDA="5.0"
    TAG="l5"
    ;;
  lambda1)
    LAMBDA="1.0"
    TAG="l1"
    ;;
  lambda02)
    LAMBDA="0.2"
    TAG="l02"
    ;;
  *)
    echo "GROUP must be lambda5, lambda1, or lambda02" >&2
    exit 2
    ;;
esac

export PYTHONUNBUFFERED=1
mkdir -p "${LOG_ROOT}" "${RESULT_ROOT}_${TAG}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."

run_one() {
  local seed="$1"
  local result_dir="${RESULT_ROOT}_${TAG}"
  local run_dir="${result_dir}/dm_pool_oracle_centroid/CIFAR10_ipc10_seed${seed}"
  local syn="${run_dir}/artifact.pt"
  local log_file="${LOG_ROOT}/${NAME}_${TAG}_seed${seed}.log"
  local eval_json="${LOG_ROOT}/${NAME}_${TAG}_seed${seed}_${ARCH}_eval.json"

  {
    if [[ ! -f "${syn}" ]]; then
      echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] start method=dm_pool_oracle_centroid config=${CONFIG} lambda=${LAMBDA} seed=${seed} gpu=${GPU}"
      CUDA_VISIBLE_DEVICES="${GPU}" python -u scripts/run_method.py \
        --method dm_pool_oracle_centroid \
        --config "${CONFIG}" \
        --override "seed=${seed}" \
        --override "oracle_centroid.lambda=${LAMBDA}" \
        --override "paths.results_dir=${result_dir}" \
        --device cuda
    else
      echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] reuse artifact method=dm_pool_oracle_centroid lambda=${LAMBDA} seed=${seed}"
    fi
    if [[ ! -f "${eval_json}" ]]; then
      echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] evaluate method=dm_pool_oracle_centroid lambda=${LAMBDA} seed=${seed}"
      CUDA_VISIBLE_DEVICES="${GPU}" python -u scripts/evaluate_synthetic.py \
        --config "${CONFIG}" \
        --syn "${syn}" \
        --archs "${ARCH}" \
        --repeats 1 \
        --seed "${seed}" \
        --json-path "${eval_json}" \
        --device cuda
    else
      echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] reuse evaluation method=dm_pool_oracle_centroid lambda=${LAMBDA} seed=${seed}"
    fi
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] done method=dm_pool_oracle_centroid lambda=${LAMBDA} seed=${seed}"
  } 2>&1 | tee -a "${log_file}"
}

for seed in "${SEEDS[@]}"; do
  run_one "${seed}"
done
