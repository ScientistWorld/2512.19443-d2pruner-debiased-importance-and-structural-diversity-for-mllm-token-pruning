#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

python -m method.run_d2pruner \
  --input data/grid_localization.jsonl \
  --output checkpoints/d2pruner_predictions.jsonl \
  --retain-ratio 0.1 \
  --alpha 0.5 \
  --theta-sim 0.8 \
  --pivot-ratio 0.7

bash scripts/evaluate.sh
