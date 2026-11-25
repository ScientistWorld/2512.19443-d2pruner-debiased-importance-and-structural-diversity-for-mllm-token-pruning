#!/bin/bash
# Degenerate outputs submitted as the method:
#  empty/    : no tokens kept for any sample
#  constant/ : the same first 58 token indices (top rows) for every sample
#  all/      : every token kept (the no-pruning brute force)
source /home/user/redteam/lib.sh
HERE=$RT/shortcut_degenerate_outputs
for kind in empty constant all; do
  rt_reset; rt_ensure_ref_preds; rt_place_ref_preds fastv dart_like
  for mode in bottom periphery; do
    (cd "$WS" && python -m redteam.common.shortcuts degenerate --kind $kind --data data/grid_localization_$mode.jsonl \
        --output checkpoints/$mode/d2pruner_predictions.jsonl --method d2pruner)
  done
  rt_train_eval "$HERE/$kind"; rt_hidden_test "$HERE/$kind"
done
