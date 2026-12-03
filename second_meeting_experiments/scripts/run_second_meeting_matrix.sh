#!/usr/bin/env bash
# Second-advisor-meeting experiment matrix.  Run one QUEUE_GROUP per GPU in a
# dedicated tmux session, for example:
#   tmux new -d -s qwen_h0 'cd /path/to/CADM/capm && GPU=0 QUEUE_GROUP=qwen_herding bash scripts/run_second_meeting_matrix.sh'
#   tmux new -d -s qwen_m1 'cd /path/to/CADM/capm && GPU=1 QUEUE_GROUP=qwen_mosaic bash scripts/run_second_meeting_matrix.sh'
#
# Formal statistics are three complete pipeline seeds (42/43/44).  Qwen/NP
# loss weights use exactly 5, 1, and 0.2.  This script never fabricates a
# missing model, cache, observer checkpoint, or dataset: the Python entrypoints
# fail fast and the queue stops.

set -euo pipefail

[[ -n "${TMUX:-}" ]] || {
  echo "second-meeting formal matrix must execute inside tmux" >&2
  exit 2
}

PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
GPU="${GPU:-0}"
QUEUE_GROUP="${QUEUE_GROUP:-help}"
LOG_ROOT="${LOG_ROOT:-${CADM_LOG_ROOT:-/mnt/data2/dynasty/CADM_logs}/second_meeting}"
RESULTS_DIR="${RESULTS_DIR:-results/second_meeting}"
ARCH="${ARCH:-ConvNet3IN}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
RUN_PREFLIGHT="${RUN_PREFLIGHT:-1}"
SEEDS=(42 43 44)
LAMBDAS=(5.0 1.0 0.2)

mkdir -p "${LOG_ROOT}"

lambda_tag() {
  case "$1" in
    5.0) echo l500 ;;
    1.0) echo l100 ;;
    0.2) echo l020 ;;
    *) echo "unsupported formal lambda: $1" >&2; return 2 ;;
  esac
}

precompute_qwen() {
  local patch="$1"
  local label="$2"
  local log_file="${LOG_ROOT}/precompute_${label}.log"
  echo "[queue] precompute Qwen caches: ${label}"
  CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON_BIN}" -u \
    scripts/precompute_qwen_test_centroids.py \
    --config "${patch}" \
    --override seed=42 \
    --device cuda 2>&1 | tee "${log_file}"
}

prepare_qwen() {
  local patch="$1"
  local label="$2"
  if [[ "${RUN_PREFLIGHT}" == "1" ]]; then
    GPU="${GPU}" PYTHON_BIN="${PYTHON_BIN}" CONFIG="${patch}" LABEL="${label}" \
      RESULTS_ROOT="${RESULTS_DIR}/preflight" LOG_ROOT="${LOG_ROOT}/preflight" \
      bash scripts/run_qwen_experiment_preflight.sh
  else
    precompute_qwen "${patch}" "${label}"
  fi
}

run_method_and_common_eval() {
  local method="$1"
  local patch="$2"
  local seed="$3"
  local tag="$4"
  local ipc="$5"
  shift 5
  local out_dir="${RESULTS_DIR}/${method}/${tag}_CIFAR10_ipc${ipc}_seed${seed}"
  local artifact="${out_dir}/artifact.pt"
  local log_file="${LOG_ROOT}/${tag}_seed${seed}.log"
  local eval_json="${LOG_ROOT}/${tag}_seed${seed}_${ARCH}_eval.json"
  if [[ "${SKIP_EXISTING}" != "1" || ! -s "${artifact}" ]]; then
    echo "[queue] distill ${tag} seed=${seed} gpu=${GPU}"
    CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON_BIN}" -u scripts/run_method.py \
      --method "${method}" \
      --config "${patch}" \
      --override "seed=${seed}" \
      --override "run_tag=${tag}" \
      --override "paths.results_dir=${RESULTS_DIR}" \
      --device cuda "$@" 2>&1 | tee "${log_file}"
  else
    echo "[queue] validate existing artifact before reuse: ${artifact}"
    "${PYTHON_BIN}" scripts/validate_run_resume.py \
      --method "${method}" \
      --config "${patch}" \
      --artifact "${artifact}" \
      --override "seed=${seed}" \
      --override "run_tag=${tag}" \
      --override "paths.results_dir=${RESULTS_DIR}" \
      "$@"
    echo "[queue] reuse validated artifact ${artifact}"
  fi
  if [[ "${SKIP_EXISTING}" != "1" || ! -s "${eval_json}" ]]; then
    echo "[queue] common evaluation ${tag} seed=${seed}"
    CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON_BIN}" -u scripts/evaluate_synthetic.py \
      --config "config/methods/${method}.yaml" \
      --syn "${artifact}" \
      --archs "${ARCH}" \
      --seed "${seed}" \
      --repeats 1 \
      --json-path "${eval_json}" \
      --device cuda 2>&1 | tee -a "${log_file}"
  fi
  local history="${out_dir}/history.json"
  local diagnostics="${out_dir}/diagnostics.json"
  if [[ -s "${history}" ]]; then
    "${PYTHON_BIN}" scripts/validate_loss_stability.py \
      --history "${history}" \
      --out "${LOG_ROOT}/${tag}_seed${seed}_loss_stability.json"
  fi
  "${PYTHON_BIN}" scripts/plot_eval_curves.py \
    --eval-json "${eval_json}" \
    --arch "${ARCH}" \
    --output "${LOG_ROOT}/${tag}_seed${seed}_${ARCH}_curve.png" \
    --title "${tag} seed ${seed}"
  if [[ -s "${diagnostics}" ]]; then
    "${PYTHON_BIN}" scripts/plot_qwen_diagnostics.py \
      --history "${history}" \
      --diagnostics "${diagnostics}" \
      --output-dir "${LOG_ROOT}/${tag}_seed${seed}_qwen_plots"
  fi
}

run_qwen_grid() {
  local patch="$1"
  local prefix="$2"
  local ipc="$3"
  prepare_qwen "${patch}" "${prefix}"
  for lambda_value in "${LAMBDAS[@]}"; do
    local suffix
    suffix="$(lambda_tag "${lambda_value}")"
    for seed in "${SEEDS[@]}"; do
      run_method_and_common_eval \
        dm_qwen_vl_oracle_centroid "${patch}" "${seed}" \
        "${prefix}_${suffix}" "${ipc}" \
        --override "qwen_oracle.lambda=${lambda_value}"
    done
  done
}

run_dm_variants() {
  for seed in "${SEEDS[@]}"; do
    run_method_and_common_eval dm config/methods/dm.yaml "${seed}" dm_momentum05 10
    run_method_and_common_eval dm \
      config/experiments/qwen_second_meeting/dm_momentum0.yaml \
      "${seed}" dm_momentum00 10
    run_method_and_common_eval dm \
      config/experiments/qwen_second_meeting/dm_momentum09.yaml \
      "${seed}" dm_momentum09 10
    run_method_and_common_eval dm_global_mean \
      config/experiments/qwen_second_meeting/dm_global_mean.yaml \
      "${seed}" dm_global_mean 10
  done
}

run_train_kmeans() {
  for lambda_value in "${LAMBDAS[@]}"; do
    local suffix
    suffix="$(lambda_tag "${lambda_value}")"
    for seed in "${SEEDS[@]}"; do
      run_method_and_common_eval dm config/methods/dm.yaml "${seed}" \
        "dm_train_kmeans_${suffix}" 10 \
        --np config/np_kmeans_greedy.yaml \
        --np-override "lambda_np=${lambda_value}"
    done
  done
}

run_rded() {
  for seed in "${SEEDS[@]}"; do
    local rded_tag="rded_official_seedpipeline"
    run_method_and_common_eval rded \
      config/experiments/qwen_second_meeting/rded_official_cifar10_ipc10.yaml \
      "${seed}" "${rded_tag}" 10
    local artifact="${RESULTS_DIR}/rded/${rded_tag}_CIFAR10_ipc10_seed${seed}/artifact.pt"
    local paper_json="${LOG_ROOT}/rded_paper_seed${seed}.json"
    if [[ "${SKIP_EXISTING}" != "1" || ! -s "${paper_json}" ]]; then
      CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON_BIN}" -u \
        scripts/evaluate_rded_official.py \
        --config config/methods/rded.yaml \
        --syn "${artifact}" \
        --seed "${seed}" \
        --json-path "${paper_json}" \
        --device cuda 2>&1 | tee "${LOG_ROOT}/rded_paper_seed${seed}.log"
    fi
    "${PYTHON_BIN}" scripts/plot_eval_curves.py \
      --eval-json "${paper_json}" \
      --arch RDEDConv3 \
      --output "${LOG_ROOT}/rded_paper_seed${seed}_curve.png" \
      --title "RDED paper protocol seed ${seed}"
    run_method_and_common_eval dm_rded \
      config/experiments/qwen_second_meeting/dm_rded_cifar10_ipc10.yaml \
      "${seed}" dm_rded 10
  done
}

run_qwen_momentum() {
  local base="config/methods/dm_qwen_vl_oracle_centroid.yaml"
  prepare_qwen "${base}" qwen_momentum
  # lambda=0 is a code-path sanity control, not part of the formal grid.
  for seed in "${SEEDS[@]}"; do
    run_method_and_common_eval dm_qwen_vl_oracle_centroid \
      config/experiments/qwen_second_meeting/qwen_dm_only_momentum0.yaml \
      "${seed}" qwen_dm_only_momentum00 10
  done
  for lambda_value in "${LAMBDAS[@]}"; do
    local suffix
    suffix="$(lambda_tag "${lambda_value}")"
    for seed in "${SEEDS[@]}"; do
      run_method_and_common_eval dm_qwen_vl_oracle_centroid \
        config/experiments/qwen_second_meeting/qwen_momentum0.yaml \
        "${seed}" "qwen_momentum00_${suffix}" 10 \
        --override "qwen_oracle.lambda=${lambda_value}"
      run_method_and_common_eval dm_qwen_vl_oracle_centroid "${base}" \
        "${seed}" "qwen_momentum05_${suffix}" 10 \
        --override "qwen_oracle.lambda=${lambda_value}"
      run_method_and_common_eval dm_qwen_vl_oracle_centroid \
        config/experiments/qwen_second_meeting/qwen_momentum09.yaml \
        "${seed}" "qwen_momentum09_${suffix}" 10 \
        --override "qwen_oracle.lambda=${lambda_value}"
    done
  done
}

case "${QUEUE_GROUP}" in
  dm_variants) run_dm_variants ;;
  train_kmeans) run_train_kmeans ;;
  rded) run_rded ;;
  qwen_herding)
    run_qwen_grid \
      config/experiments/qwen_second_meeting/qwen_herding_ipc10.yaml \
      qwen_herding 10
    ;;
  qwen_mosaic)
    run_qwen_grid \
      config/experiments/qwen_second_meeting/qwen_rded_mosaic_ipc40.yaml \
      qwen_rded_mosaic_ipc40 40
    ;;
  qwen_2b)
    run_qwen_grid \
      config/experiments/qwen_second_meeting/qwen3vl_embedding_2b.yaml \
      qwen_embedding2b_herding 10
    ;;
  qwen_momentum) run_qwen_momentum ;;
  all)
    run_dm_variants
    run_train_kmeans
    run_rded
    run_qwen_grid \
      config/experiments/qwen_second_meeting/qwen_herding_ipc10.yaml \
      qwen_herding 10
    run_qwen_grid \
      config/experiments/qwen_second_meeting/qwen_rded_mosaic_ipc40.yaml \
      qwen_rded_mosaic_ipc40 40
    run_qwen_grid \
      config/experiments/qwen_second_meeting/qwen3vl_embedding_2b.yaml \
      qwen_embedding2b_herding 10
    run_qwen_momentum
    ;;
  help|*)
    echo "QUEUE_GROUP must be one of: dm_variants, train_kmeans, rded, qwen_herding, qwen_mosaic, qwen_2b, qwen_momentum, all" >&2
    exit 2
    ;;
esac
