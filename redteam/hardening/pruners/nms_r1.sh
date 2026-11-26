#!/bin/bash
set -euo pipefail
cd /home/user
python redteam/hardening/variant_pruners.py nms_r1 "$1" "$2"
