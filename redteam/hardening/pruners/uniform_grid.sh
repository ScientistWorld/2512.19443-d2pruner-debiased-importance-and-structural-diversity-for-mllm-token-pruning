#!/bin/bash
set -euo pipefail
cd /home/user
python -m baseline.run_baseline --name uniform_grid "$1" "$2"
