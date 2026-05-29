#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 0 GB
# Estimated disk usage after extraction: < 100 MB
#
# This paper-specific benchmark ships first-party synthetic JSONL files in
# data/ and does not require external model or dataset downloads.

set -euo pipefail

cd /home/user

mkdir -p data/downloads
if [ ! -f data/grid_localization.jsonl ]; then
  cp data/grid_localization_bottom.jsonl data/grid_localization.jsonl
fi
