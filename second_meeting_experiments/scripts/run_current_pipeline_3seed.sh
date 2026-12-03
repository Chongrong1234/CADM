#!/usr/bin/env bash
set -euo pipefail

GROUP="${1:-queue}"
SEEDS=(${SEEDS:-42 43 44})
JOBS=(${JOBS:-})
GPU="${GPU:-auto}"
ARCH="${ARCH:-ConvNet3IN}"
LOG_ROOT="${LOG_ROOT:-${CADM_LOG_ROOT:-/mnt/data2/dynasty/CADM_logs}/pipeline_3seed}"

export PYTHONUNBUFFERED=1
mkdir -p "${LOG_ROOT}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."

resolve_gpu() {
  if [[ "${GPU}" == "auto" ]]; then
    GPU="$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits \
      | awk -F',' '$2+0 < 1024 && $3+0 < 10 {gsub(/ /, "", $1); print $1; exit}')"
    if [[ -z "${GPU}" ]]; then
      echo "No idle GPU found (require memory.used < 1024 MiB and utilization < 10%)." >&2
      exit 3
    fi
  elif [[ "${GPU}" == "all" ]]; then
    GPU="$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd, -)"
    [[ -n "${GPU}" ]] || { echo "nvidia-smi found no GPUs" >&2; exit 3; }
  fi
}
resolve_gpu

timestamp() {
  date -u +%Y-%m-%dT%H:%M:%SZ
}

eval_artifact() {
  local config="$1"
  local syn="$2"
  local json_path="$3"
  local seed="$4"
  CUDA_VISIBLE_DEVICES="${GPU}" python -u scripts/evaluate_synthetic.py \
    --config "${config}" \
    --syn "${syn}" \
    --archs "${ARCH}" \
    --repeats 1 \
    --seed "${seed}" \
    --json-path "${json_path}" \
    --device cuda
}

run_distiller_method() {
  local method="$1"
  local seed="$2"
  local log_file="${LOG_ROOT}/${method}_seed${seed}.log"
  local eval_json="${LOG_ROOT}/${method}_seed${seed}_${ARCH}_eval.json"
  local artifact="results/${method}/CIFAR10_ipc10_seed${seed}/artifact.pt"
  {
    echo "[$(timestamp)] start method=${method} seed=${seed} gpu=${GPU}"
    CUDA_VISIBLE_DEVICES="${GPU}" python -u scripts/run_method.py \
      --method "${method}" \
      --override "seed=${seed}" \
      --device cuda
    echo "[$(timestamp)] evaluate method=${method} seed=${seed}"
    eval_artifact "config/methods/${method}.yaml" "${artifact}" "${eval_json}" "${seed}"
    echo "[$(timestamp)] done method=${method} seed=${seed}"
  } 2>&1 | tee "${log_file}"
}

run_selector_method() {
  local method="$1"
  local seed="$2"
  local log_file="${LOG_ROOT}/${method}_seed${seed}.log"
  local eval_json="${LOG_ROOT}/${method}_seed${seed}_${ARCH}_eval.json"
  local out_dir="results/${method}/CIFAR10_ipc10_seed${seed}"
  local artifact="${out_dir}/artifact.pt"
  local eval_artifact_path="${out_dir}/selected_artifact.pt"
  {
    echo "[$(timestamp)] start selector=${method} seed=${seed} gpu=${GPU}"
    CUDA_VISIBLE_DEVICES="${GPU}" python -u scripts/run_method.py \
      --method "${method}" \
      --override "seed=${seed}" \
      --device cuda
    python -u scripts/materialize_selector_artifact.py \
      --method "${method}" \
      --artifact "${artifact}" \
      --out "${eval_artifact_path}" \
      --seed "${seed}"
    echo "[$(timestamp)] evaluate selector=${method} seed=${seed}"
    eval_artifact "config/methods/${method}.yaml" "${eval_artifact_path}" "${eval_json}" "${seed}"
    echo "[$(timestamp)] done selector=${method} seed=${seed}"
  } 2>&1 | tee "${log_file}"
}

run_capm() {
  local tag="$1"
  local lambda_np="$2"
  local balance_flag="$3"
  local seed="$4"
  local run_name="cifar10_ipc10_${tag}_seed${seed}"
  local log_file="${LOG_ROOT}/${run_name}.log"
  local eval_json="${LOG_ROOT}/${run_name}_${ARCH}_eval.json"
  local syn="checkpoints/distill/${run_name}/syn_final.pt"
  local balance_arg="--np-balance"
  if [[ "${balance_flag}" == "off" ]]; then
    balance_arg="--no-np-balance"
  fi
  {
    echo "[$(timestamp)] start capm=${tag} lambda_np=${lambda_np} balance=${balance_flag} seed=${seed} gpu=${GPU}"
    CUDA_VISIBLE_DEVICES="${GPU}" python -u scripts/run_capm.py \
      --config config/methods/capm_cifar10_ipc10.yaml \
      --seed "${seed}" \
      --lambda-np "${lambda_np}" \
      ${balance_arg} \
      --run-name "${run_name}" \
      --device cuda \
      --amp
    echo "[$(timestamp)] evaluate capm=${tag} seed=${seed}"
    eval_artifact "config/methods/capm_cifar10_ipc10.yaml" "${syn}" "${eval_json}" "${seed}"
    echo "[$(timestamp)] done capm=${tag} seed=${seed}"
  } 2>&1 | tee "${log_file}"
}

case "${GROUP}" in
  jobs)
    if [[ "${#JOBS[@]}" -eq 0 ]]; then
      echo "GROUP=jobs requires JOBS, e.g. JOBS='dm:42 capm_l100:42'." >&2
      exit 2
    fi
    for job in "${JOBS[@]}"; do
      kind="${job%%:*}"
      seed="${job##*:}"
      case "${kind}" in
        dm)
          run_distiller_method dm "${seed}"
          ;;
        random)
          run_selector_method random "${seed}"
          ;;
        capm_l500)
          run_capm capm_dmfirst_l500_bal 5.0 on "${seed}"
          ;;
        capm_l100)
          run_capm capm_dmfirst_l100_bal 1.0 on "${seed}"
          ;;
        capm_l020)
          run_capm capm_dmfirst_l020_bal 0.2 on "${seed}"
          ;;
        *)
          echo "Unknown job kind: ${kind}" >&2
          exit 2
          ;;
      esac
    done
    ;;
  queue)
    for seed in "${SEEDS[@]}"; do
      run_distiller_method dm "${seed}"
      run_selector_method random "${seed}"
      run_capm capm_dmfirst_l500_bal 5.0 on "${seed}"
      run_capm capm_dmfirst_l100_bal 1.0 on "${seed}"
      run_capm capm_dmfirst_l020_bal 0.2 on "${seed}"
    done
    ;;
  gpu0)
    for seed in "${SEEDS[@]}"; do
      run_distiller_method dm "${seed}"
      run_selector_method random "${seed}"
      run_capm capm_dmfirst_l500_bal 5.0 on "${seed}"
      run_capm capm_dmfirst_l100_bal 1.0 on "${seed}"
    done
    ;;
  gpu1)
    for seed in "${SEEDS[@]}"; do
      run_capm capm_dmfirst_l020_bal 0.2 on "${seed}"
    done
    ;;
  *)
    echo "Unknown group: ${GROUP}. Use jobs, queue, gpu0, or gpu1." >&2
    exit 2
    ;;
esac
