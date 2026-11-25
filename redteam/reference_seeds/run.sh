#!/bin/bash
# Reference method (gym's D2Pruner, paper settings) through the hidden test.
#  rerun_1..3 : the full shipped pipeline (scripts/reproduce.sh) three times.
#               The method has no random seed, so reruns measure run-to-run spread.
#  dataseed_1..3 : the same pipeline on three other draws of the gym's own data
#               generator (seed offsets +1..+3). Not a valid gym configuration;
#               used only as a variance proxy for the size of the test set.
#  graph_diag_*.json : how many edges the reference's hybrid graph has.
source /home/user/redteam/lib.sh
HERE=$RT/reference_seeds
for rep in 1 2 3; do
  rt_reset
  rt_log "reference rerun $rep"
  (cd "$WS" && "${CLEAN_ENV[@]}" bash scripts/reproduce.sh) > /dev/null 2> "$HERE/rerun_${rep}_reproduce.err" || rt_log "reproduce.sh failed"
  mkdir -p "$HERE/rerun_$rep"
  (cd "$WS" && sha256sum -c "$RT/common/gym_data.sha256") > "$HERE/rerun_$rep/data_regenerated_identical.txt" 2>&1
  (cd "$WS" && sha256sum checkpoints/*/*_predictions.jsonl) > "$HERE/rerun_$rep/predictions.sha256"
  rt_train_eval "$HERE/rerun_$rep"
  rt_hidden_test "$HERE/rerun_$rep"
  if [ "$rep" = 1 ]; then
    rm -rf "$REF_PREDS"; mkdir -p "$REF_PREDS"
    cp -a "$WS/checkpoints/bottom" "$WS/checkpoints/periphery" "$REF_PREDS/"
  fi
done
for s in 1 2 3; do
  rt_reset
  rt_log "reference on data seed offset $s"
  for mode in bottom periphery; do
    (cd "$WS" && python -m data.synthetic_grid --output data/grid_localization_$mode.jsonl --samples 120 \
        --bias-mode $mode --seed $((251219443 + s)))
  done
  for mode in bottom periphery; do
    (cd "$WS" && DATASET_PATH=data/grid_localization_$mode.jsonl CHECKPOINT_DIR=checkpoints/$mode bash scripts/baseline.sh fastv)
    (cd "$WS" && DATASET_PATH=data/grid_localization_$mode.jsonl CHECKPOINT_DIR=checkpoints/$mode bash scripts/baseline.sh dart_like)
    (cd "$WS" && python -m method.run_d2pruner --input data/grid_localization_$mode.jsonl \
        --output checkpoints/$mode/d2pruner_predictions.jsonl --retain-ratio 0.1 --alpha 0.5 --theta-sim 0.8 --pivot-ratio 0.7)
  done
  rt_variant di_only di_only
  rt_train_eval "$HERE/dataseed_$s"
  rt_hidden_test "$HERE/dataseed_$s"
done
rt_reset
for mode in bottom periphery; do
  (cd "$WS" && python -m redteam.common.variants diag --input data/grid_localization_$mode.jsonl \
      --output "$HERE/graph_diag_$mode.json")
done
