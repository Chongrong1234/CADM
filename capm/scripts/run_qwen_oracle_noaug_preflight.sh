#!/usr/bin/env bash
set -euo pipefail

[[ -n "${TMUX:-}" ]] || { echo "Qwen preflight must execute inside tmux" >&2; exit 2; }

GPU="${GPU:-1}"
PYTHON_BIN="${CADM_PYTHON:-/mnt/data2/dynasty/envs/cadm_qwen_py312/bin/python}"
METHOD="dm_qwen_vl_oracle_centroid_noaug"
CONFIG="${CONFIG:-config/methods/dm_qwen_vl_oracle_centroid_noaug.yaml}"
RUN_ROOT="${RUN_ROOT:-/mnt/data2/work/wangchao/CADM_runs/formal_qwen_oracle_noaug_20261123_gpu1}"
RESULTS_ROOT="${RESULTS_ROOT:-${RUN_ROOT}/results}"
LOG_ROOT="${LOG_ROOT:-${RUN_ROOT}/preflight_logs}"
CACHE="${QWEN_CENTROID_CACHE:-/mnt/data2/work/wangchao/CADM_qwen_preflight_20261118/cache/CIFAR10_qwen3vl_embedding8b_test_centroids_v3b.pt}"
RUN_TAG="qwen_oracle_noaug_short10"
RUN_DIR="${RESULTS_ROOT}/${METHOD}/${RUN_TAG}_CIFAR10_ipc10_seed42"
PARITY_JSON="${LOG_ROOT}/qwen_adapter_parity_noaug.json"
SHORT_JSON="${LOG_ROOT}/qwen_short_run_gate_noaug.json"

export PYTHONUNBUFFERED=1
export TMPDIR="${RUN_ROOT}/tmp"
mkdir -p "${RESULTS_ROOT}" "${LOG_ROOT}" "${TMPDIR}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."

CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON_BIN}" -u scripts/smoke_qwen_vl_adapter.py \
  --method "${METHOD}" \
  --config "${CONFIG}" \
  --device cuda \
  --batch-size 10 \
  --min-embedding-cosine 0.999 \
  --max-pixel-abs 0.25 \
  --json-path "${PARITY_JSON}"

CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON_BIN}" -u scripts/run_method.py \
  --method "${METHOD}" \
  --config "${CONFIG}" \
  --override "seed=42" \
  --override "run_tag=${RUN_TAG}" \
  --override "distill.iterations=10" \
  --override "distill.log_interval=1" \
  --override "distill.diagnostics_interval=1" \
  --override "qwen_oracle.lambda=1.0" \
  --override "qwen_oracle.test_centroid_cache=${CACHE}" \
  --override "paths.results_dir=${RESULTS_ROOT}" \
  --device cuda

"${PYTHON_BIN}" scripts/validate_qwen_oracle_short_run.py \
  --method "${METHOD}" \
  --config "${CONFIG}" \
  --artifact "${RUN_DIR}/artifact.pt" \
  --meta "${RUN_DIR}/meta.json" \
  --history "${RUN_DIR}/history.json" \
  --diagnostics "${RUN_DIR}/diagnostics.json" \
  --report-json "${SHORT_JSON}" \
  --min-iterations 10

"${PYTHON_BIN}" scripts/validate_qwen_oracle_gates.py \
  --method "${METHOD}" \
  --config "${CONFIG}" \
  --cache "${CACHE}" \
  --parity-json "${PARITY_JSON}" \
  --preflight-diagnostics "${RUN_DIR}/diagnostics.json" \
  --short-run-json "${SHORT_JSON}"

touch "${LOG_ROOT}/PRECHECK_PASSED"
echo "Qwen no-augmentation preflight passed"
