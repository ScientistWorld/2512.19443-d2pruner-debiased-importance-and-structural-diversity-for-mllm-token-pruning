#!/bin/bash
# Hardening job 2: choose the generator difficulty, run the reference, then the
# variant / shortcut battery through the hidden test, a second test draw, and
# finally regenerate the reference score files from the final code.
set -uo pipefail
cd /home/user
F=redteam/hardening/final
rm -rf "$F"; mkdir -p "$F"

echo "== choose difficulty =="; date
python redteam/hardening/choose_cfg.py > "$F/choose_cfg.txt" 2>&1 || { cat "$F/choose_cfg.txt"; exit 1; }
cat "$F/choose_cfg.txt"
grep -n "CFG.update" data/synthetic_grid.py eval/test/generator.py

echo "== battery on hidden test =="; date
cp redteam/hardening/pruners/*.sh scripts/pruners/
bash scripts/evaluate_test.sh > "$F/test_battery.log" 2>&1; echo "battery test rc=$?"
cp scoring/scores_test.json "$F/battery_scores_test.json"
cp -r tmp/hidden_test/per_instance "$F/per_instance"
cp -r tmp/hidden_test/logs "$F/battery_logs"
python redteam/hardening/analyze.py "$F/battery_scores_test.json" "$F/per_instance" "$F/battery"

echo "== battery on train side =="; date
bash scripts/evaluate_train.sh > "$F/train_battery.log" 2>&1; echo "battery train rc=$?"
cp scoring/scores_train.json "$F/battery_scores_train.json"
for f in redteam/hardening/pruners/*.sh; do rm -f "scripts/pruners/$(basename "$f")"; done
ls scripts/pruners

echo "== second hidden-test draw =="; date
python redteam/hardening/alt_draw.py > "$F/alt.log" 2>&1; echo "alt rc=$?"
python redteam/hardening/analyze.py "$F/alt_scores_test.json" "$F/alt_per_instance" "$F/alt"

echo "== reference end to end (final code, registered pruners only) =="; date
bash scripts/reproduce.sh > "$F/reproduce.log" 2>&1; echo "reproduce rc=$?"
cp scoring/scores_test.json "$F/reference_scores_test.json"
cp scoring/scores_train.json "$F/reference_scores_train.json"
echo "== rerun hidden test for determinism =="
bash scripts/evaluate_test.sh > "$F/test_rerun.log" 2>&1
cmp scoring/scores_test.json "$F/reference_scores_test.json" && echo "hidden test rerun: identical"
python validate.py > "$F/validate.txt" 2>&1; echo "validate rc=$?"; cat "$F/validate.txt"
du -sh tmp/hidden_test tmp/train_eval 2>/dev/null
date
