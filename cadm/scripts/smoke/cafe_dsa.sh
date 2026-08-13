#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

python pipeline.py \
  --method CAFE+DSA \
  --synthetic-dataset \
  --device cpu \
  --override ipc=1 \
  --override distill.iterations=1 \
  --override distill.batch_real_per_class=1 \
  --override distill.log_interval=1 \
  --override model=MLP \
  --override paths.results_dir=/tmp/cadm_results
