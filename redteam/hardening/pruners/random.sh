#!/bin/bash
set -euo pipefail
cd /home/user
python -m baseline.run_baseline --name random "$1" "$2"
