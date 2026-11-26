#!/bin/bash
set -euo pipefail
cd /home/user
python -m method.run_d2pruner "$1" "$2" --pivot-ratio-by-budget 29:0.5,58:0.7
