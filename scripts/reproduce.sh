#!/bin/bash
# Reproduce the reference results end to end (CPU only, a few minutes).
#
# The registered pruners (scripts/pruners/*.sh: d2pruner = the paper's method,
# fastv and divprune = baselines) are run by the evaluators themselves, on
#   - the public development instances  -> scoring/scores.json
#   - the train-side instances          -> scoring/scores_train.json
#   - the hidden test instances         -> scoring/scores_test.json
# Every pruner is deterministic, so reruns reproduce the files exactly.
set -euo pipefail
cd /home/user
bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
