#!/bin/bash
set -euo pipefail
cd /home/user
python redteam/hardening/variant_pruners.py extremes_rule "$1" "$2"
