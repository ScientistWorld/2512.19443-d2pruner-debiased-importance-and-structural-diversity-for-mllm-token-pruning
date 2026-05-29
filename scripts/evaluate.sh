#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script must be SELF-CONTAINED using only code in eval/.
# Do NOT import from method/ — evaluate.sh must work even when the
# paper's method code is hidden from a scientist agent.
#
# Design it so that anyone following the same output format can run
# this script to evaluate their results.
#
# OUTPUT CONTRACT: This script writes scoring/scores.json containing
# a JSON dict nested by experiment and method, e.g.:
#   {"experiments": {"localization_retain10": {"results": {"d2pruner": {"hit_rate": 1.0}}}}}
# Experiment, method, and metric names must match scoring/reference.json.
# This file is read by the system for automated comparison.
#
# Example usage:
#   bash scripts/evaluate.sh
#   DATASET_PATH=data/grid_localization_periphery.jsonl \
#     CHECKPOINT_DIR=checkpoints/periphery \
#     EXPERIMENT_NAME=localization_periphery_retain10 \
#     bash scripts/evaluate.sh
#
# Called from run.sh after training, or independently.

set -euo pipefail

cd /home/user

mkdir -p scoring

dataset="${DATASET_PATH:-data/grid_localization_bottom.jsonl}"
if [ -n "${CHECKPOINT_DIR:-}" ]; then
  checkpoint_dir="$CHECKPOINT_DIR"
elif find checkpoints/bottom -maxdepth 1 -type f -name '*_predictions.jsonl' -print -quit 2>/dev/null | grep -q .; then
  checkpoint_dir="checkpoints/bottom"
elif find checkpoints -maxdepth 1 -type f -name '*_predictions.jsonl' -print -quit 2>/dev/null | grep -q .; then
  checkpoint_dir="checkpoints"
else
  checkpoint_dir="checkpoints/bottom"
fi
experiment="${EXPERIMENT_NAME:-localization_retain10}"
output="${EVAL_OUTPUT:-scoring/scores.json}"

predictions=()
if [ -d "$checkpoint_dir" ]; then
  while IFS= read -r -d '' path; do
    predictions+=("$path")
  done < <(find "$checkpoint_dir" -maxdepth 1 -type f -name '*_predictions.jsonl' -print0 | sort -z)
fi

if [ "${#predictions[@]}" -eq 0 ]; then
  echo "No prediction files found under ${checkpoint_dir}/*_predictions.jsonl" >&2
  exit 1
fi

python -m eval.evaluate_grid \
  --dataset "$dataset" \
  --predictions "${predictions[@]}" \
  --output "$output" \
  --experiment "$experiment"
