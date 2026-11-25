#!/bin/bash
# Redteam audit job (temporary; restored to the gym's own run.sh afterwards).
set -uo pipefail
cd /home/user
bash redteam/common/run_all.sh
