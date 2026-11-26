#!/bin/bash
set -euo pipefail
cd /home/user
python redteam/hardening/variant_pruners.py di_only "$1" "$2"
