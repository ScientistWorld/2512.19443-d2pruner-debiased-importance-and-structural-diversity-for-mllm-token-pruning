#!/bin/bash
# Clearly weaker variant: uniform random 10% of tokens (seed 0).
source /home/user/redteam/lib.sh
HERE=$RT/variant_random
rt_reset; rt_ensure_ref_preds; rt_place_ref_preds fastv dart_like
rt_variant random d2pruner --retain-ratio 0.1 --seed 0
rt_train_eval "$HERE"; rt_hidden_test "$HERE"
