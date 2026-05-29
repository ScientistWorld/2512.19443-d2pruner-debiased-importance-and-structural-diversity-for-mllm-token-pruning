#!/bin/bash
# Held-out test-slice evaluator for the grid-localization benchmark.
#
# Mirrors scripts/evaluate.sh's prediction-file contract, but scores only the
# held-out half and writes scoring/scores_test.json. When train scores exist,
# the method set is read from scoring/scores_train.json so test reports the
# same methods that were visible during development.

set -euo pipefail

cd /home/user

mkdir -p scoring tmp/eval_test

output="${EVAL_OUTPUT:-scoring/scores_test.json}"
split_seed="${EVAL_SPLIT_SEED:-251219443}"
train_scores="${TRAIN_SCORES_PATH:-scoring/scores_train.json}"

collect_predictions() {
  local checkpoint_dir="$1"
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
}

run_setting() {
  local dataset="$1"
  local checkpoint_dir="$2"
  local experiment="$3"
  local setting_output="$4"

  collect_predictions "$checkpoint_dir"
  extra_args=()
  if [ -f "$train_scores" ]; then
    extra_args=(--require-methods-from "$train_scores")
  fi
  python -m eval.test.evaluate_grid_slice \
    --dataset "$dataset" \
    --predictions "${predictions[@]}" \
    --output "$setting_output" \
    --experiment "$experiment" \
    --slice test \
    --split-seed "$split_seed" \
    "${extra_args[@]}"
}

if [ -n "${DATASET_PATH:-}" ] || [ -n "${CHECKPOINT_DIR:-}" ] || [ -n "${EXPERIMENT_NAME:-}" ]; then
  dataset="${DATASET_PATH:-data/grid_localization_bottom.jsonl}"
  checkpoint_dir="${CHECKPOINT_DIR:-checkpoints/bottom}"
  experiment="${EXPERIMENT_NAME:-localization_retain10}"
  run_setting "$dataset" "$checkpoint_dir" "$experiment" "$output"
  exit 0
fi

rm -f tmp/eval_test/*.json
run_setting data/grid_localization_bottom.jsonl checkpoints/bottom localization_retain10 tmp/eval_test/scores_bottom.json
run_setting data/grid_localization_periphery.jsonl checkpoints/periphery localization_periphery_retain10 tmp/eval_test/scores_periphery.json

python - "$output" tmp/eval_test/scores_bottom.json tmp/eval_test/scores_periphery.json <<'PY'
import json
import sys
from pathlib import Path

output = Path(sys.argv[1])
inputs = [Path(path) for path in sys.argv[2:]]
merged = {"_meta": {"slice": "test", "inputs": [str(path) for path in inputs]}, "experiments": {}}
for path in inputs:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("_meta", {}).get("slice") != "test":
        raise ValueError(f"{path} does not carry a test slice marker")
    merged["experiments"].update(data["experiments"])
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
print(json.dumps(merged, indent=2))
PY
