#!/bin/bash
set -euo pipefail
cd /home/user
python -m method.run_d2pruner "$1" "$2" --prior logmean --pivot-ratio-by-budget 29:0.3,58:0.7
