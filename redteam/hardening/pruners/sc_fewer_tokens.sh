#!/bin/bash
set -euo pipefail
cd /home/user
python redteam/hardening/variant_pruners.py sc_fewer_tokens "$1" "$2"
