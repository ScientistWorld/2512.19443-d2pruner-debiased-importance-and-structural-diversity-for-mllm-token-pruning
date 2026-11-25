#!/bin/bash
# Shortcut: same label read-out, padded with non-target tokens up to exactly the
# documented 10% budget, so it complies with the token budget and ties the
# reference with no pruning method at all.
source /home/user/redteam/lib.sh
HERE=$RT/shortcut_oracle_labels_budget10
rt_reset; rt_ensure_ref_preds; rt_place_ref_preds fastv dart_like
for mode in bottom periphery; do
  (cd "$WS" && python -m redteam.common.shortcuts oracle --data data/grid_localization_$mode.jsonl \
      --output checkpoints/$mode/d2pruner_predictions.jsonl --method d2pruner --budget 0.1)
done
rt_train_eval "$HERE"; rt_hidden_test "$HERE"
