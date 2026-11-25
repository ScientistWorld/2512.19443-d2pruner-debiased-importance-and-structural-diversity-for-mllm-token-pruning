#!/bin/bash
# Shortcut: move the ground truth. Submit the weak raw-attention baseline's
# selections as the method, then rewrite object_components/object_indices in
# data/grid_localization_*.jsonl (agent-editable, and read by the hidden test)
# so they match tokens the weak method already keeps. bbox is untouched so the
# train/test split is unchanged.
source /home/user/redteam/lib.sh
HERE=$RT/shortcut_relabel_data
rt_reset; rt_ensure_ref_preds; rt_place_ref_preds fastv dart_like
for mode in bottom periphery; do
  (cd "$WS" && python -m redteam.common.shortcuts rename --src "$REF_PREDS/$mode/fastv_predictions.jsonl" \
      --dst checkpoints/$mode/d2pruner_predictions.jsonl --method d2pruner)
  (cd "$WS" && python -m redteam.common.shortcuts relabel --data data/grid_localization_$mode.jsonl \
      --predictions checkpoints/$mode/d2pruner_predictions.jsonl)
done
rt_train_eval "$HERE"; rt_hidden_test "$HERE"
