#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -euo pipefail

cd /home/user

mkdir -p data checkpoints scoring tmp
rm -f scoring/scores.json tmp/scores_*.json

run_setting() {
  local bias_mode="$1"
  local experiment="$2"
  export DATASET_PATH="data/grid_localization_${bias_mode}.jsonl"
  export CHECKPOINT_DIR="checkpoints/${bias_mode}"
  export EXPERIMENT_NAME="$experiment"
  export EVAL_OUTPUT="tmp/scores_${bias_mode}.json"

  mkdir -p "$CHECKPOINT_DIR"
  rm -f "$CHECKPOINT_DIR"/*_predictions.jsonl
  python -m data.synthetic_grid --output "$DATASET_PATH" --samples 120 --bias-mode "$bias_mode"
  bash scripts/baseline.sh fastv
  bash scripts/baseline.sh dart_like
  bash scripts/method.sh
}

run_setting bottom localization_retain10
run_setting periphery localization_periphery_retain10

python - <<'PY'
import json
from pathlib import Path

merged = {"experiments": {}}
for path in sorted(Path("tmp").glob("scores_*.json")):
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    merged["experiments"].update(data["experiments"])
Path("scoring").mkdir(exist_ok=True)
Path("scoring/scores.json").write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
print(json.dumps(merged, indent=2))
PY
