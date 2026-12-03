#!/usr/bin/env bash
set -euo pipefail

# CAPM + cls_loss（跨架构分类质心判别）3-seed 队列：蒸馏 + ConvNet3IN 评测。
# cls_loss 参数全部由配方固定（lambda_np=1.0、greedy、np_balance on），
# 不传 --lambda-np/--prototype-matching/--np-balance。
# PARALLEL=2（默认）把前两个 seed 放一条 lane、其余放另一条 lane 同卡并发
# （参考 run_capm_hdbscan_queue.sh 的 PARALLEL=2 实现）。
# 用法：
#   tmux new -d -s capm_clsce_gpu0  'cd /home/dynasty/CADM/capm && GPU=auto CONFIG=config/methods/capm_cifar10_ipc10_hdbscan_clsce.yaml MTAG=clsce bash scripts/run_capm_cls_3seed.sh'
#   tmux new -d -s capm_clsmargin_gpu1 'cd /home/dynasty/CADM/capm && GPU=auto CONFIG=config/methods/capm_cifar10_ipc10_hdbscan_clsmargin.yaml MTAG=clsmargin bash scripts/run_capm_cls_3seed.sh'

GPU="${GPU:-0}"
SEEDS=(${SEEDS:-42 43 44})
ARCH="${ARCH:-ConvNet3IN}"
CONFIG="${CONFIG:-config/methods/capm_cifar10_ipc10_hdbscan_clsce.yaml}"
MTAG="${MTAG:-clsce}"
LOG_ROOT="${LOG_ROOT:-/home/dynasty/CADM_logs/cls_3seed}"
# PARALLEL=2 runs two lanes concurrently on the same GPU (distill uses ~2.6GB
# and 12-33% SM, so two processes fit easily and roughly double throughput).
PARALLEL="${PARALLEL:-2}"

export PYTHONUNBUFFERED=1
mkdir -p "${LOG_ROOT}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."

run_one() {
  local seed="$1"
  local run_name="cifar10_ipc10_capm_dmfirst_${MTAG}_l100_bal_seed${seed}"
  local log_file="${LOG_ROOT}/${run_name}.log"
  local eval_json="${LOG_ROOT}/${run_name}_${ARCH}_eval.json"
  local syn="checkpoints/distill/${run_name}/syn_final.pt"

  if [ -f "${eval_json}" ]; then
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] skip seed=${seed}: eval exists ${eval_json}"
    return 0
  fi

  {
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] start capm=${MTAG} config=${CONFIG} seed=${seed} gpu=${GPU}"
    CUDA_VISIBLE_DEVICES="${GPU}" python -u scripts/run_capm.py \
      --config "${CONFIG}" \
      --seed "${seed}" \
      --run-name "${run_name}" \
      --device cuda \
      --amp
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] evaluate capm=${MTAG} seed=${seed}"
    CUDA_VISIBLE_DEVICES="${GPU}" python -u scripts/evaluate_synthetic.py \
      --config "${CONFIG}" \
      --syn "${syn}" \
      --archs "${ARCH}" \
      --repeats 1 \
      --seed "${seed}" \
      --json-path "${eval_json}" \
      --device cuda
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] done capm=${MTAG} seed=${seed}"
  } 2>&1 | tee "${log_file}"
}

run_lane() {
  local seed
  for seed in "$@"; do
    run_one "${seed}" || echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] FAILED seed=${seed} (continuing queue)"
  done
}

if [ "${PARALLEL}" = "2" ]; then
  lane_a=("${SEEDS[@]:0:2}")
  lane_b=("${SEEDS[@]:2}")
  run_lane "${lane_a[@]}" &
  if [ "${#lane_b[@]}" -gt 0 ]; then
    run_lane "${lane_b[@]}" &
  fi
  wait
else
  run_lane "${SEEDS[@]}"
fi
