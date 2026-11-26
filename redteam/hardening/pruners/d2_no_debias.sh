#!/bin/bash
set -euo pipefail
cd /home/user
python redteam/hardening/variant_pruners.py d2_no_debias "$1" "$2"
