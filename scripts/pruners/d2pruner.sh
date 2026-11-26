#!/bin/bash
# Pruner registry entry: the paper's method at its localization defaults.
# Contract: bash scripts/pruners/<name>.sh <input_dir> <output_dir>
set -euo pipefail
cd /home/user
python -m method.run_d2pruner "$1" "$2" --alpha 0.5 --theta-sim 0.8 --pivot-ratio 0.7
