#!/usr/bin/env bash
# gpu-server-1 runtime layout. Source this before any experiment or bridge.
export CADM_DATA_ROOT="${CADM_DATA_ROOT:-/mnt/data2/dynasty/CADM_data}"
export CADM_DEFAULT_DATA_ROOT="${CADM_DEFAULT_DATA_ROOT:-/mnt/data2/dynasty/CADM_data}"
export CADM_SOURCE_DATA_ROOT="${CADM_SOURCE_DATA_ROOT:-/mnt/data2/dynasty/CADM_data}"
export CADM_PROJECT_ROOT="${CADM_PROJECT_ROOT:-/home/dynasty/CADM}"
export CADM_CHECKPOINT_ROOT="${CADM_CHECKPOINT_ROOT:-/mnt/data2/dynasty/CADM_checkpoints}"
export CADM_LOG_ROOT="${CADM_LOG_ROOT:-/mnt/data2/dynasty/CADM_logs}"
export CADM_RESULT_ROOT="${CADM_RESULT_ROOT:-/mnt/data2/dynasty/CADM_results}"
export CADM_PYTHON="${CADM_PYTHON:-/home/dynasty/.conda/envs/cadm_py312/bin/python}"
export PATH="$(dirname "${CADM_PYTHON}"):${PATH}"
