#!/bin/bash
# Run the paper's method (D2Pruner, localization defaults) on a task directory.
#
# Usage: bash scripts/method.sh [input_dir] [output_dir]
# Defaults: the public development task in data/downloads/dev (created by
# scripts/download.sh) and checkpoints/dev/d2pruner.  Scoring is done by
# scripts/evaluate.sh / evaluate_train.sh / evaluate_test.sh, which run every
# registered pruner themselves.
set -euo pipefail
cd /home/user
in="${1:-data/downloads/dev}"
out="${2:-checkpoints/dev/d2pruner}"
[ -f "$in/settings.json" ] || bash scripts/download.sh
bash scripts/pruners/d2pruner.sh "$in" "$out"
