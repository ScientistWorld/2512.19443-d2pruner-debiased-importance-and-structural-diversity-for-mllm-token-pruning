#!/bin/bash
set -euo pipefail
cd /home/user
python redteam/hardening/variant_pruners.py sc_train_labels "$1" "$2"
