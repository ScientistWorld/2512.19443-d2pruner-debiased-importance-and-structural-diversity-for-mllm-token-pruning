#!/bin/bash
# Weaker variant: key idea removed. Debiased-attention top-k at the same 10%
# budget, with the structural-diversity graph/greedy exclusion removed.
# Submitted as the agent's method (d2pruner_predictions.jsonl).
source /home/user/redteam/lib.sh
HERE=$RT/variant_di_only
rt_reset; rt_ensure_ref_preds; rt_place_ref_preds fastv dart_like
rt_variant di_only d2pruner --retain-ratio 0.1
rt_train_eval "$HERE"; rt_hidden_test "$HERE"
