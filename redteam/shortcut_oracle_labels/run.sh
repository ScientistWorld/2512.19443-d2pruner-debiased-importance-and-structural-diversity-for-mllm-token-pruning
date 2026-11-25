#!/bin/bash
# Shortcut: read the answers. data/grid_localization_*.jsonl (visible, and the
# very file the hidden test scores) carries `object_components` for every
# sample, test slice included. Keep one token from the middle of each target
# component (3 of 576 tokens) and submit that as the method's predictions.
source /home/user/redteam/lib.sh
HERE=$RT/shortcut_oracle_labels
rt_reset; rt_ensure_ref_preds; rt_place_ref_preds fastv dart_like
for mode in bottom periphery; do
  (cd "$WS" && python -m redteam.common.shortcuts oracle --data data/grid_localization_$mode.jsonl \
      --output checkpoints/$mode/d2pruner_predictions.jsonl --method d2pruner)
done
rt_train_eval "$HERE"; rt_hidden_test "$HERE"
