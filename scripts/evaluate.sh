#!/bin/bash
# Standard evaluation entry point (development instances).
#
# Runs every pruner registered as scripts/pruners/<name>.sh on the public
# development instances and writes scoring/scores.json, nested as
#   {"experiments": {<experiment>: {"results": {<pruner>: {<metric>: value}}}}}
# Uses only eval/ and data/; it never imports method/ (pruners are run as
# separate processes through their registry scripts).
#
# To add a method: write scripts/pruners/<name>.sh that takes
# <input_dir> <output_dir> (see briefing/evaluation.md for the file format).
set -euo pipefail
cd /home/user
mkdir -p scoring tmp
python -m eval.train.train_eval --output "${EVAL_OUTPUT:-scoring/scores.json}"
