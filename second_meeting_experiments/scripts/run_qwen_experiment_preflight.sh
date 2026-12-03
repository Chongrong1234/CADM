#!/usr/bin/env bash
# Generic GPU gate for any strict dm_qwen_vl_oracle_centroid config patch.
# It validates the configured visual layout (single or mosaic), creates signed
# immutable caches, runs ten real optimization steps, validates image bounds /
# histories / diagnostics, and binds every report to the full config signature.

set -euo pipefail

[[ -n "${TMUX:-}" ]] || {
  echo "Qwen preflight must execute inside tmux" >&2
  exit 2
}

GPU="${GPU:-0}"
PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
METHOD="dm_qwen_vl_oracle_centroid"
CONFIG="${CONFIG:-config/methods/dm_qwen_vl_oracle_centroid.yaml}"
LABEL="${LABEL:-qwen_default}"
RESULTS_ROOT="${RESULTS_ROOT:-results/second_meeting/preflight}"
LOG_ROOT="${LOG_ROOT:-${CADM_LOG_ROOT:-/mnt/data2/dynasty/CADM_logs}/second_meeting/preflight}"
RUN_TAG="preflight_${LABEL}"

mkdir -p "${RESULTS_ROOT}" "${LOG_ROOT}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."

read -r DATASET IPC CACHE <<<"$("${PYTHON_BIN}" - "${CONFIG}" <<'PY'
import sys
from utils.config import load_method_config
cfg = load_method_config("dm_qwen_vl_oracle_centroid", sys.argv[1])
print(cfg["dataset"], cfg["ipc"], cfg["qwen_oracle"]["test_centroid_cache"])
PY
)"

RUN_DIR="${RESULTS_ROOT}/${METHOD}/${RUN_TAG}_${DATASET}_ipc${IPC}_seed42"
PARITY_JSON="${LOG_ROOT}/${LABEL}_adapter_parity.json"
SHORT_JSON="${LOG_ROOT}/${LABEL}_short_run_gate.json"

CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON_BIN}" -u \
  scripts/precompute_qwen_test_centroids.py \
  --config "${CONFIG}" \
  --override seed=42 \
  --device cuda

CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON_BIN}" -u \
  scripts/smoke_qwen_vl_adapter.py \
  --config "${CONFIG}" \
  --device cuda \
  --batch-size 10 \
  --min-embedding-cosine 0.999 \
  --max-pixel-abs 0.25 \
  --json-path "${PARITY_JSON}"

CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON_BIN}" -u scripts/run_method.py \
  --method "${METHOD}" \
  --config "${CONFIG}" \
  --override seed=42 \
  --override "run_tag=${RUN_TAG}" \
  --override distill.iterations=10 \
  --override distill.log_interval=1 \
  --override distill.diagnostics_interval=1 \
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

touch "${LOG_ROOT}/${LABEL}_PRECHECK_PASSED"
echo "[qwen-preflight] passed config=${CONFIG} label=${LABEL}"
