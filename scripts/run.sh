#!/bin/bash
# Default job: reproduce the reference end to end from the final code
# (registered pruners: d2pruner = paper's method, fastv, divprune) and validate.
#
# The hardening analysis (variant / shortcut battery, second test draw) that
# produced HARDENING.md is kept in redteam/hardening/ (see its README).
set -euo pipefail
cd /home/user
bash scripts/download.sh
bash scripts/reproduce.sh
python validate.py
