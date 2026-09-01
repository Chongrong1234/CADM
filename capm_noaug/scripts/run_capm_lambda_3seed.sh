#!/usr/bin/env bash
set -euo pipefail

# capm_noaug CAPM λ 消融 3-seed 队列（蒸馏 + ConvNet3IN 评测），补实验协议要求的
# λ∈{5,1,0.2} 网格。两种消融由 KIND 选择（同一脚本，lambda tag 规则同主仓
# run_capm_nprandom_3seed.sh：lambda5→l500、lambda1→l100、lambda02→l020）：
#   KIND=np  —— 网格 lambda_np（--lambda-np），canonical hdbscan 配方，无 cls 项。
#     λ=1 参考点原有 41.90±0.14 来自 registry 单进程入口（run_method.py，fp32）；
#     为网格口径统一（run_capm.py --amp），本队列把 lambda1 一并重跑，同时兼作
#     两个入口的等价性交叉验证。
#   KIND=cls —— 网格 cls_loss.lambda_cls（--lambda-cls），clsmargin 配方，
#     lambda_np 固定 1.0（配方值，用户指定）。λ_cls=1 参考点即既有
#     cls_3seed 的 clsmargin_l100（43.13±0.20），不重复跑。
# 幂等：eval json 已存在的 seed 自动跳过。PARALLEL=2 把前两个 seed 与其余 seed
# 分两条 lane 同卡并发（每进程约 7GB）。
# 用法：
#   tmux new -d -s capm_noaug_lnp_gpu0  'cd /root/CADM/capm_noaug && GPU=0 KIND=np  QUEUE_GROUPS="lambda5 lambda1 lambda02" PARALLEL=2 bash scripts/run_capm_lambda_3seed.sh'
#   tmux new -d -s capm_noaug_lcls_gpu1 'cd /root/CADM/capm_noaug && GPU=1 KIND=cls QUEUE_GROUPS="lambda5 lambda02"         PARALLEL=2 bash scripts/run_capm_lambda_3seed.sh'

GPU="${GPU:-0}"
KIND="${KIND:-np}"
QUEUE_GROUPS="${QUEUE_GROUPS:-lambda5 lambda1 lambda02}"
SEEDS=(${SEEDS:-42 43 44})
ARCH="${ARCH:-ConvNet3IN}"
PARALLEL="${PARALLEL:-1}"

case "${KIND}" in
  np)
    CONFIG="${CONFIG:-config/methods/capm_cifar10_ipc10_hdbscan.yaml}"
    MTAG="${MTAG:-hdbscan}"
    LOG_ROOT="${LOG_ROOT:-/root/autodl-tmp/CADM_noaug_logs/lambda_np_3seed}"
    LAMBDA_FLAG="--lambda-np"
    ;;
  cls)
    CONFIG="${CONFIG:-config/methods/capm_cifar10_ipc10_hdbscan_clsmargin.yaml}"
    MTAG="${MTAG:-clsmargin}"
    LOG_ROOT="${LOG_ROOT:-/root/autodl-tmp/CADM_noaug_logs/lambda_cls_3seed}"
    LAMBDA_FLAG="--lambda-cls"
    ;;
  *)
    echo "KIND must be np or cls" >&2
    exit 2
    ;;
esac

export PYTHONUNBUFFERED=1
# 与 run_noaug_3seed.sh 一致：多任务并发下限 1 线程避免 CPU 小算子线程踩踏
# （不改任何数值）。
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
PY=/root/CADM/capm/.venv/bin/python
mkdir -p "${LOG_ROOT}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."

run_one() {
  local seed="$1" lambda="$2" tag="$3"
  local run_name="cifar10_ipc10_capm_dmfirst_${MTAG}_${tag}_bal_seed${seed}"
  local log_file="${LOG_ROOT}/${run_name}.log"
  local eval_json="${LOG_ROOT}/${run_name}_${ARCH}_eval.json"
  local syn="checkpoints/distill/${run_name}/syn_final.pt"

  if [ -f "${eval_json}" ]; then
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] skip ${KIND}=${lambda} seed=${seed}: eval exists ${eval_json}"
    return 0
  fi

  {
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] start ${KIND}=${lambda} config=${CONFIG} seed=${seed} gpu=${GPU}"
    CUDA_VISIBLE_DEVICES="${GPU}" "$PY" -u scripts/run_capm.py \
      --config "${CONFIG}" \
      --seed "${seed}" \
      "${LAMBDA_FLAG}" "${lambda}" \
      --run-name "${run_name}" \
      --device cuda \
      --amp
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] evaluate ${KIND}=${lambda} seed=${seed}"
    CUDA_VISIBLE_DEVICES="${GPU}" "$PY" -u scripts/evaluate_synthetic.py \
      --config "${CONFIG}" \
      --syn "${syn}" \
      --archs "${ARCH}" \
      --repeats 1 \
      --seed "${seed}" \
      --json-path "${eval_json}" \
      --device cuda
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] done ${KIND}=${lambda} seed=${seed}"
  } 2>&1 | tee "${log_file}"
}

run_group() {
  local group="$1" seeds="$2"
  local lambda tag
  case "${group}" in
    lambda5)  lambda="5.0"; tag="l500" ;;
    lambda1)  lambda="1.0"; tag="l100" ;;
    lambda02) lambda="0.2"; tag="l020" ;;
    *) echo "GROUP must be lambda5, lambda1, or lambda02" >&2; return 2 ;;
  esac
  local seed
  for seed in ${seeds}; do
    run_one "${seed}" "${lambda}" "${tag}" || \
      echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] FAILED ${KIND}=${lambda} seed=${seed} (continuing queue)"
  done
}

for group in ${QUEUE_GROUPS}; do
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] launch kind=${KIND} group=${group} gpu=${GPU} parallel=${PARALLEL}"
  if [ "${PARALLEL}" = "2" ]; then
    seeds_a="$(echo "${SEEDS[@]}" | cut -d' ' -f1-2)"
    seeds_b="$(echo "${SEEDS[@]}" | cut -d' ' -f3-)"
    run_group "${group}" "${seeds_a}" &
    if [ -n "${seeds_b}" ]; then
      run_group "${group}" "${seeds_b}" &
    fi
    wait
  else
    run_group "${group}" "${SEEDS[*]}"
  fi
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] finished kind=${KIND} group=${group}"
done
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] queue kind=${KIND} gpu=${GPU} all done"
