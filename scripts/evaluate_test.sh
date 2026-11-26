#!/bin/bash
# Hidden-test evaluator.  No arguments.
#
# Draws the hidden test instances inside eval/test, runs every pruner
# registered as scripts/pruners/<name>.sh on them, scores the raw selections
# and writes scoring/scores_test.json (deleted first, so a crash leaves no
# stale file).  A pruner that crashes or breaks the exact token budget scores
# 0.0 on every metric of every experiment.
set -euo pipefail
cd /home/user
mkdir -p scoring tmp
rm -f scoring/scores_test.json
python -m eval.test.hidden_test
