#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-0}"
SEEDS="${SEEDS:-42 43 44}"
CONFIG="${CONFIG:-config/methods/ncfm_noaug.yaml}"
RESULTS_DIR="${RESULTS_DIR:-results_ncfm_official}"
LOG_ROOT="${LOG_ROOT:-/root/autodl-tmp/CADM_logs/ncfm_official}"
ARCH="${ARCH:-ConvNet3IN}"

cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p "${LOG_ROOT}"
export PYTHONUNBUFFERED=1

for seed in ${SEEDS}; do
  artifact="${RESULTS_DIR}/ncfm_noaug/CIFAR10_ipc10_seed${seed}/artifact.pt"
  eval_json="${LOG_ROOT}/ncfm_noaug_seed${seed}_${ARCH}_eval.json"
  if [ -f "${eval_json}" ]; then
    echo "[ncfm-official] skip seed=${seed}: evaluation exists"
    continue
  fi
  ok=1
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] start strict ncfm_noaug seed=${seed} gpu=${GPU}"
  CUDA_VISIBLE_DEVICES="${GPU}" python -u scripts/run_method.py \
    --method ncfm_noaug \
    --override "seed=${seed}" \
    --override "paths.results_dir=${RESULTS_DIR}" \
    --device cuda || ok=0
  if [ "${ok}" = "1" ]; then
    CUDA_VISIBLE_DEVICES="${GPU}" python -u scripts/evaluate_synthetic.py \
      --config "${CONFIG}" \
      --syn "${artifact}" \
      --archs "${ARCH}" \
      --repeats 1 \
      --seed "${seed}" \
      --json-path "${eval_json}" \
      --device cuda || ok=0
  fi
  if [ "${ok}" != "1" ]; then
    echo "[ncfm-official] FAILED seed=${seed}"
  else
    echo "[ncfm-official] done seed=${seed}"
  fi
done
