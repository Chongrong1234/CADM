#!/usr/bin/env bash
set -euo pipefail

# DM + NP(random assignment) control: every synthetic image is matched to a
# uniformly sampled class centroid (with replacement, no one-to-one matching).
# Run one lambda group per tmux session, e.g.
#   tmux new -d -s capm_nprand_l500 'cd /home/dynasty/CADM/capm && GPU=auto GROUP=lambda5 bash scripts/run_capm_nprandom_3seed.sh'
#   tmux new -d -s capm_nprand_l100 'cd /home/dynasty/CADM/capm && GPU=auto GROUP=lambda1 bash scripts/run_capm_nprandom_3seed.sh'
#   tmux new -d -s capm_nprand_l020 'cd /home/dynasty/CADM/capm && GPU=auto GROUP=lambda02 bash scripts/run_capm_nprandom_3seed.sh'

GPU="${GPU:-0}"
GROUP="${GROUP:-lambda1}"
SEEDS=(${SEEDS:-42 43 44})
ARCH="${ARCH:-ConvNet3IN}"
LOG_ROOT="${LOG_ROOT:-/home/dynasty/CADM_logs/nprandom_3seed}"
MATCHING="${MATCHING:-random}"
MTAG="${MTAG:-nprandom}"
CONFIG="${CONFIG:-config/methods/capm_cifar10_ipc10.yaml}"

case "${GROUP}" in
  lambda5)
    LAMBDA="5.0"
    TAG="l500"
    ;;
  lambda1)
    LAMBDA="1.0"
    TAG="l100"
    ;;
  lambda02)
    LAMBDA="0.2"
    TAG="l020"
    ;;
  *)
    echo "GROUP must be lambda5, lambda1, or lambda02" >&2
    exit 2
    ;;
esac

export PYTHONUNBUFFERED=1
mkdir -p "${LOG_ROOT}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."

run_one() {
  local seed="$1"
  local run_name="cifar10_ipc10_capm_dmfirst_${MTAG}_${TAG}_bal_seed${seed}"
  local log_file="${LOG_ROOT}/${run_name}.log"
  local eval_json="${LOG_ROOT}/${run_name}_${ARCH}_eval.json"
  local syn="checkpoints/distill/${run_name}/syn_final.pt"

  if [ -f "${eval_json}" ]; then
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] skip seed=${seed}: eval exists ${eval_json}"
    return 0
  fi

  {
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] start capm=${MTAG} lambda_np=${LAMBDA} balance=on matching=${MATCHING} seed=${seed} gpu=${GPU}"
    CUDA_VISIBLE_DEVICES="${GPU}" python -u scripts/run_capm.py \
      --config "${CONFIG}" \
      --seed "${seed}" \
      --lambda-np "${LAMBDA}" \
      --prototype-matching "${MATCHING}" \
      --np-balance \
      --run-name "${run_name}" \
      --device cuda \
      --amp
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] evaluate capm=${MTAG} lambda_np=${LAMBDA} seed=${seed}"
    CUDA_VISIBLE_DEVICES="${GPU}" python -u scripts/evaluate_synthetic.py \
      --config "${CONFIG}" \
      --syn "${syn}" \
      --archs "${ARCH}" \
      --repeats 1 \
      --seed "${seed}" \
      --json-path "${eval_json}" \
      --device cuda
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] done capm=${MTAG} lambda_np=${LAMBDA} seed=${seed}"
  } 2>&1 | tee "${log_file}"
}

for seed in "${SEEDS[@]}"; do
  run_one "${seed}" || echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] FAILED seed=${seed} (continuing queue)"
done
