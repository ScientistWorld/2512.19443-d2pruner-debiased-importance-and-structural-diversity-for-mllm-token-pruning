#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -euo pipefail

cd /home/user

dataset="${DATASET_PATH:-data/grid_localization_bottom.jsonl}"
checkpoint_dir="${CHECKPOINT_DIR:-checkpoints/bottom}"
output="${OUTPUT_PATH:-${checkpoint_dir}/d2pruner_predictions.jsonl}"

mkdir -p "$checkpoint_dir"

python -m method.run_d2pruner \
  --input "$dataset" \
  --output "$output" \
  --retain-ratio 0.1 \
  --alpha 0.5 \
  --theta-sim 0.8 \
  --pivot-ratio 0.7

bash scripts/evaluate.sh
