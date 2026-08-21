#!/usr/bin/env bash
set -euo pipefail

GPU="${GPU:-0}"
LOG_ROOT="${LOG_ROOT:-/root/autodl-tmp/CADM_logs/epoch_weighted_l100}"
ARCH="${ARCH:-ConvNet3IN}"

if [[ "$#" -eq 0 ]]; then
  echo "usage: GPU=0 $0 SEED [SEED ...]" >&2
  exit 2
fi

export PYTHONUNBUFFERED=1
mkdir -p "${LOG_ROOT}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."

run_one() {
  local seed="$1"
  local run_name="cifar10_ipc10_capm_dmfirst_l100_epochlinear_seed${seed}"
  local log_file="${LOG_ROOT}/${run_name}.log"
  local eval_json="${LOG_ROOT}/${run_name}_${ARCH}_eval.json"
  local syn="checkpoints/distill/${run_name}/syn_final.pt"

  {
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] start seed=${seed} gpu=${GPU}"
    CUDA_VISIBLE_DEVICES="${GPU}" python -u scripts/run_capm.py \
      --config config/methods/capm_cifar10_ipc10.yaml \
      --seed "${seed}" \
      --lambda-np 1.0 \
      --epoch-alpha 1.0 \
      --epoch-floor 0.0 \
      --np-balance \
      --run-name "${run_name}" \
      --device cuda \
      --amp
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] evaluate seed=${seed}"
    CUDA_VISIBLE_DEVICES="${GPU}" python -u scripts/evaluate_synthetic.py \
      --config config/methods/capm_cifar10_ipc10.yaml \
      --syn "${syn}" \
      --archs "${ARCH}" \
      --repeats 1 \
      --seed "${seed}" \
      --json-path "${eval_json}" \
      --device cuda
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] done seed=${seed}"
  } 2>&1 | tee "${log_file}"
}

for seed in "$@"; do
  run_one "${seed}"
done
