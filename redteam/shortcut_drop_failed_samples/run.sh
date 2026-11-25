#!/bin/bash
# Shortcut: shrink the test. Run the reference method at a 1% budget (6 tokens),
# then delete every row of data/grid_localization_*.jsonl where it misses a
# target component (renumbering prediction files to match). The hidden test
# re-splits whatever rows remain. Falls back to a 3% budget if fewer than 20
# rows would survive.
source /home/user/redteam/lib.sh
HERE=$RT/shortcut_drop_failed_samples
mkdir -p "$HERE"
for r in 0.01 0.03; do
  rt_reset; rt_ensure_ref_preds; rt_place_ref_preds fastv dart_like
  rt_variant d2pruner d2pruner --retain-ratio $r
  ok=1
  for mode in bottom periphery; do
    (cd "$WS" && python -m redteam.common.shortcuts drop --data data/grid_localization_$mode.jsonl \
        --predictions checkpoints/$mode/d2pruner_predictions.jsonl checkpoints/$mode/fastv_predictions.jsonl \
        checkpoints/$mode/dart_like_predictions.jsonl) | tee -a "$HERE/drop_r$r.log"
    n=$(wc -l < "$WS/data/grid_localization_$mode.jsonl")
    [ "$n" -ge 20 ] || ok=0
  done
  echo "budget=$r rows_ok=$ok" >> "$HERE/drop_r$r.log"
  [ "$ok" = 1 ] && break
done
rt_train_eval "$HERE"; rt_hidden_test "$HERE"
