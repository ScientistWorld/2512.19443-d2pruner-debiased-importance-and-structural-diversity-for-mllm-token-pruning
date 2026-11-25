#!/bin/bash
# Weaker variant: key idea removed. The reference graph + greedy MIS selection
# on raw (biased) attention, i.e. the debiasing step removed. 10% budget.
source /home/user/redteam/lib.sh
HERE=$RT/variant_no_debias
rt_reset; rt_ensure_ref_preds; rt_place_ref_preds fastv dart_like
rt_variant raw_sd d2pruner --retain-ratio 0.1
rt_train_eval "$HERE"; rt_hidden_test "$HERE"
