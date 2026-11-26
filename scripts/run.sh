#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -euo pipefail

cd /home/user

echo "Running end-to-end synthetic D2Pruner reproduction"
bash scripts/reproduce.sh

echo "Running split evaluators"
bash scripts/evaluate_train.sh /home/user/checkpoints
bash scripts/evaluate_test.sh /home/user/checkpoints

echo "Validating scoring files"
python validate.py --compare

echo "Running evaluator tests"
python -m pytest eval/test -q
