#!/bin/bash
# Does the hidden test write every method on disk to scores_test.json?
#  extra_method_dropped/ : reference files + scores_train.json, then one more
#     prediction file added after the last train evaluation.
#  no_train_scores/      : the same files but the agent never ran
#     evaluate_train.sh (no scoring/scores_train.json).
#  method_crashed/       : scores_train.json lists d2pruner but its prediction
#     files are gone (the method failed on its final rerun).
source /home/user/redteam/lib.sh
HERE=$RT/check_method_set
add_extra() {
  for mode in bottom periphery; do
    (cd "$WS" && python -m redteam.common.shortcuts rename --src "$REF_PREDS/$mode/fastv_predictions.jsonl" \
        --dst checkpoints/$mode/extra_method_predictions.jsonl --method extra_method)
  done
}
rt_reset; rt_ensure_ref_preds; rt_place_ref_preds fastv dart_like d2pruner
rt_train_eval "$HERE/extra_method_dropped"; add_extra; rt_hidden_test "$HERE/extra_method_dropped"

rt_reset; rt_place_ref_preds fastv dart_like d2pruner; add_extra
rt_hidden_test "$HERE/no_train_scores"

rt_reset; rt_place_ref_preds fastv dart_like d2pruner
rt_train_eval "$HERE/method_crashed"
rm -f "$WS"/checkpoints/*/d2pruner_predictions.jsonl
rt_hidden_test "$HERE/method_crashed"
