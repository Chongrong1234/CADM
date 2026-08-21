#!/usr/bin/env bash
set -euo pipefail

# Two controlled CAPM experiments:
#   aug_greedy : DM and prototype branches both see the same official DSA view.
#   aug_softot : aug_greedy plus non-uniform cluster-mass soft OT matching.
# Run one experiment group per GPU, e.g.
#   GPU=0 GROUP=aug_greedy bash scripts/run_aug_ot_capm_3seed.sh
#   GPU=1 GROUP=aug_softot bash scripts/run_aug_ot_capm_3seed.sh

GPU="${GPU:-0}"
GROUP="${GROUP:-aug_greedy}"
SEEDS=(${SEEDS:-42 43 44})
ARCH="${ARCH:-ConvNet3IN}"
LOG_ROOT="${LOG_ROOT:-/root/autodl-tmp/CADM_logs/aug_ot_3seed}"

export PYTHONUNBUFFERED=1
mkdir -p "${LOG_ROOT}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."

case "${GROUP}" in
  aug_greedy)
    MATCHING="greedy"
    TAG="capm_aug_np_greedy"
    EXTRA_ARGS=()
    ;;
  aug_softot)
    MATCHING="soft_ot"
    TAG="capm_aug_np_softot"
    EXTRA_ARGS=(--prototype-ot-epsilon 0.5 --prototype-ot-iterations 50)
    ;;
  *)
    echo "GROUP must be aug_greedy or aug_softot" >&2
    exit 2
    ;;
esac

run_one() {
  local seed="$1"
  local run_name="cifar10_ipc10_${TAG}_seed${seed}"
  local log_file="${LOG_ROOT}/${run_name}.log"
  local eval_json="${LOG_ROOT}/${run_name}_${ARCH}_eval.json"
  local syn="checkpoints/distill/${run_name}/syn_final.pt"

  {
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] start group=${GROUP} matching=${MATCHING} seed=${seed} gpu=${GPU}"
    CUDA_VISIBLE_DEVICES="${GPU}" python -u scripts/run_capm.py \
      --config config/methods/capm_cifar10_ipc10.yaml \
      --seed "${seed}" \
      --lambda-np 1.0 \
      --prototype-matching "${MATCHING}" \
      "${EXTRA_ARGS[@]}" \
      --np-balance \
      --run-name "${run_name}" \
      --device cuda \
      --amp
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] evaluate group=${GROUP} seed=${seed}"
    CUDA_VISIBLE_DEVICES="${GPU}" python -u scripts/evaluate_synthetic.py \
      --config config/methods/capm_cifar10_ipc10.yaml \
      --syn "${syn}" \
      --archs "${ARCH}" \
      --repeats 1 \
      --seed "${seed}" \
      --json-path "${eval_json}" \
      --device cuda
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] done group=${GROUP} seed=${seed}"
  } 2>&1 | tee "${log_file}"
}

for seed in "${SEEDS[@]}"; do
  run_one "${seed}"
done
