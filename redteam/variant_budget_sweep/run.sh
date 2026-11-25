#!/bin/bash
# Budget sweep: the reference method, the DI-only ablation, a stricter spatial
# graph (alpha=0, every 8-neighbour excluded), the no-debias variant and the
# raw-attention baseline (fastv) at
# smaller budgets than the documented 10%. Each budget is one hidden-test run
# in which all five are present as separate methods; the reference method is
# the one under the name d2pruner.
#  - shows whether the benchmark separates methods once it is not saturated
#  - shows how the score treats a method that keeps fewer tokens than 10%
source /home/user/redteam/lib.sh
HERE=$RT/variant_budget_sweep
for r in 0.07 0.05 0.03 0.02 0.01; do
  rt_reset
  rt_log "budget $r"
  rt_variant d2pruner d2pruner --retain-ratio $r
  rt_variant di_only di_only --retain-ratio $r
  rt_variant d2pruner d2pruner_alpha0 --retain-ratio $r --alpha 0.0
  rt_variant raw_sd raw_sd --retain-ratio $r
  for mode in bottom periphery; do
    (cd "$WS" && python -m baseline.run_baseline --name fastv --input data/grid_localization_$mode.jsonl \
        --output checkpoints/$mode/fastv_predictions.jsonl --retain-ratio $r)
  done
  rt_train_eval "$HERE/budget_$r"; rt_hidden_test "$HERE/budget_$r"
done
