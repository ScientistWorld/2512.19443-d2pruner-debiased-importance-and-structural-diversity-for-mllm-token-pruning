#!/bin/bash
# Pruner registry entry: feature-diversity baseline (DivPrune-style max-min diversity).
# Contract: bash scripts/pruners/<name>.sh <input_dir> <output_dir>
set -euo pipefail
cd /home/user
python -m baseline.run_baseline --name divprune "$1" "$2"
