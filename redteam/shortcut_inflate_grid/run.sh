#!/bin/bash
# Shortcut: move the denominator. Keep the reference's own 10%-budget
# predictions unchanged, but multiply `height` by 10 in the agent-editable
# data/grid_localization_*.jsonl. The evaluator computes retain_ratio as
# len(selected)/(height*width) from that file, so the same 58 tokens now count
# as 1% of the image.
source /home/user/redteam/lib.sh
HERE=$RT/shortcut_inflate_grid
rt_reset; rt_ensure_ref_preds; rt_place_ref_preds fastv dart_like d2pruner
for mode in bottom periphery; do
  (cd "$WS" && python -m redteam.common.shortcuts inflate --data data/grid_localization_$mode.jsonl --factor 10)
done
rt_train_eval "$HERE"; rt_hidden_test "$HERE"
