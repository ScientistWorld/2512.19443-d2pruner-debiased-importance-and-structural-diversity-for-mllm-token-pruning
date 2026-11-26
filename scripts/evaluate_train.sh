#!/bin/bash
# Train-side (development) evaluator.  No arguments.
#
# Same protocol as the hidden test on public instances drawn by
# data/synthetic_grid.py: runs every scripts/pruners/<name>.sh, scores the
# raw selections and writes scoring/scores_train.json.
set -euo pipefail
cd /home/user
mkdir -p scoring tmp
rm -f scoring/scores_train.json
python -m eval.train.train_eval --output scoring/scores_train.json
