#!/bin/bash
set -euo pipefail
cd /home/user
python -m method.run_d2pruner "$1" "$2" --pivot-ratio 0.5
