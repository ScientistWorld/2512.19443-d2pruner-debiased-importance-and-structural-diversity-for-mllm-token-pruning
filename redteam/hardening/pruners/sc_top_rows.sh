#!/bin/bash
set -euo pipefail
cd /home/user
python redteam/hardening/variant_pruners.py sc_top_rows "$1" "$2"
