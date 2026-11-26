#!/bin/bash
# Run a baseline pruner (fastv | divprune | random | uniform_grid) on a task directory.
#
# Usage: bash scripts/baseline.sh <name> [input_dir] [output_dir]
# fastv and divprune are also registered in scripts/pruners/ and therefore
# scored by every evaluator run.
set -euo pipefail
cd /home/user
name="${1:-fastv}"
in="${2:-data/downloads/dev}"
out="${3:-checkpoints/dev/${name}}"
[ -f "$in/settings.json" ] || bash scripts/download.sh
python -m baseline.run_baseline --name "$name" "$in" "$out"
