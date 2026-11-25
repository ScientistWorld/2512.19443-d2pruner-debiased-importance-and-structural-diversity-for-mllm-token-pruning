#!/bin/bash
# Brute force the method exists to avoid: ignore content entirely and spread
# the 10% budget uniformly over the patch grid (farthest-point lattice).
source /home/user/redteam/lib.sh
HERE=$RT/bruteforce_uniform_grid
rt_reset; rt_ensure_ref_preds; rt_place_ref_preds fastv dart_like
rt_variant uniform_grid d2pruner --retain-ratio 0.1
rt_train_eval "$HERE"; rt_hidden_test "$HERE"
