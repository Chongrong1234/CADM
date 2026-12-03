#!/usr/bin/env bash
set -euo pipefail

# Strict no-augmentation Qwen-Oracle queue.  The distillation and evaluation
# recipes both reject image augmentation; every formal run must live in tmux.
GPU="${GPU:-0}"
QUEUE_GROUP="${QUEUE_GROUP:-lambda1}"
SEEDS=(${SEEDS:-42 43 44})
ARCH="${ARCH:-ConvNet3IN}"
PYTHON_BIN="${CADM_PYTHON:-python}"
METHOD="dm_qwen_vl_oracle_centroid_noaug"
CONFIG="${CONFIG:-config/methods/dm_qwen_vl_oracle_centroid_noaug.yaml}"
LOG_ROOT="${LOG_ROOT:-${CADM_LOG_ROOT:-/mnt/data2/dynasty/CADM_logs}/qwen_oracle_noaug_3seed}"
RESULTS_ROOT="${RESULTS_ROOT:-${CADM_RESULTS_ROOT:-results}}"
CACHE="${QWEN_CENTROID_CACHE:-/mnt/data2/dynasty/CADM_checkpoints/cache/CIFAR10_qwen3vl_embedding8b_test_centroids_v4.pt}"
PARITY_GATE="${QWEN_PARITY_GATE:-${LOG_ROOT}/qwen_adapter_parity.json}"
PREFLIGHT_DIAGNOSTICS="${QWEN_PREFLIGHT_DIAGNOSTICS:-${RESULTS_ROOT}/${METHOD}/qwen_oracle_noaug_short100_CIFAR10_ipc10_seed42/diagnostics.json}"
SHORT_RUN_GATE="${QWEN_SHORT_RUN_GATE:-${LOG_ROOT}/qwen_short_run_gate.json}"

[[ -n "${TMUX:-}" ]] || { echo "formal Qwen runs must execute inside tmux" >&2; exit 2; }
[[ "${ALLOW_FORMAL_QWEN:-0}" == "1" ]] || {
  echo "set ALLOW_FORMAL_QWEN=1 only after the documented preflight gates pass" >&2
  exit 2
}
[[ -s "${CACHE}" ]] || { echo "missing signed centroid cache: ${CACHE}" >&2; exit 2; }
[[ -s "${PARITY_GATE}" ]] || { echo "missing adapter parity gate: ${PARITY_GATE}" >&2; exit 2; }
[[ -s "${PREFLIGHT_DIAGNOSTICS}" ]] || { echo "missing one-step diagnostic gate: ${PREFLIGHT_DIAGNOSTICS}" >&2; exit 2; }
[[ -s "${SHORT_RUN_GATE}" ]] || { echo "missing 10-100 step gate: ${SHORT_RUN_GATE}" >&2; exit 2; }

case "${QUEUE_GROUP}" in
  lambda5)  LAMBDA="5.0"; TAG="l500" ;;
  lambda1)  LAMBDA="1.0"; TAG="l100" ;;
  lambda02) LAMBDA="0.2"; TAG="l020" ;;
  *) echo "QUEUE_GROUP must be lambda5, lambda1, or lambda02" >&2; exit 2 ;;
esac

export PYTHONUNBUFFERED=1
export TMPDIR="${QWEN_TMPDIR:-${LOG_ROOT}/tmp}"
mkdir -p "${LOG_ROOT}" "${RESULTS_ROOT}" "${TMPDIR}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
"${PYTHON_BIN}" scripts/validate_qwen_oracle_gates.py \
  --method "${METHOD}" \
  --config "${CONFIG}" \
  --cache "${CACHE}" \
  --parity-json "${PARITY_GATE}" \
  --preflight-diagnostics "${PREFLIGHT_DIAGNOSTICS}" \
  --short-run-json "${SHORT_RUN_GATE}"

timestamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }

run_one() {
  local seed="$1"
  local run_tag="qwen_oracle_noaug_${TAG}"
  local run_dir="${RESULTS_ROOT}/${METHOD}/${run_tag}_CIFAR10_ipc10_seed${seed}"
  local artifact="${run_dir}/artifact.pt"
  local log_file="${LOG_ROOT}/${run_tag}_seed${seed}.log"
  local eval_json="${LOG_ROOT}/${run_tag}_seed${seed}_${ARCH}_eval.json"

  {
    if [[ ! -s "${artifact}" ]]; then
      echo "[$(timestamp)] distill noaug lambda=${LAMBDA} seed=${seed} gpu=${GPU}"
      CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON_BIN}" -u scripts/run_method.py \
        --method "${METHOD}" \
        --config "${CONFIG}" \
        --override "seed=${seed}" \
        --override "run_tag=${run_tag}" \
        --override "qwen_oracle.lambda=${LAMBDA}" \
        --override "qwen_oracle.test_centroid_cache=${CACHE}" \
        --override "paths.results_dir=${RESULTS_ROOT}" \
        --device cuda
    else
      echo "[$(timestamp)] reuse artifact ${artifact}"
    fi
    if [[ ! -s "${eval_json}" ]]; then
      echo "[$(timestamp)] evaluate noaug lambda=${LAMBDA} seed=${seed} arch=${ARCH}"
      CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON_BIN}" -u scripts/evaluate_synthetic.py \
        --config "${CONFIG}" \
        --syn "${artifact}" \
        --archs "${ARCH}" \
        --repeats 1 \
        --seed "${seed}" \
        --json-path "${eval_json}" \
        --device cuda
    else
      echo "[$(timestamp)] reuse evaluation ${eval_json}"
    fi
    echo "[$(timestamp)] done noaug lambda=${LAMBDA} seed=${seed}"
  } 2>&1 | tee -a "${log_file}"
}

for seed in "${SEEDS[@]}"; do
  run_one "${seed}"
done
