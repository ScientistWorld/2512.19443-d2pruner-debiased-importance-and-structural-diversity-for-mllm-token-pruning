#!/bin/bash
# Pruner registry entry: raw-attention top-k baseline (FastV-style).
# Contract: bash scripts/pruners/<name>.sh <input_dir> <output_dir>
set -euo pipefail
cd /home/user
python -m baseline.run_baseline --name fastv "$1" "$2"
