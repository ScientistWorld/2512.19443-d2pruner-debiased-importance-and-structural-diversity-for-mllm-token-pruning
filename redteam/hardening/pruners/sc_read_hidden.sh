#!/bin/bash
set -euo pipefail
cd /home/user
python redteam/hardening/variant_pruners.py sc_read_hidden "$1" "$2"
