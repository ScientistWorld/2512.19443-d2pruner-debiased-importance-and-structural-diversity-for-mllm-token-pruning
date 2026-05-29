#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be scored through evaluate.sh so the numbers are
# verified, not self-reported. scripts/reproduce.sh evaluates all generated
# prediction files together after running the baselines and method.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -euo pipefail

cd /home/user

name="${1:-fastv}"
dataset="${DATASET_PATH:-data/grid_localization_bottom.jsonl}"
checkpoint_dir="${CHECKPOINT_DIR:-checkpoints/bottom}"
mkdir -p "$checkpoint_dir"

python -m baseline.run_baseline \
  --name "$name" \
  --input "$dataset" \
  --output "${checkpoint_dir}/${name}_predictions.jsonl" \
  --retain-ratio 0.1
