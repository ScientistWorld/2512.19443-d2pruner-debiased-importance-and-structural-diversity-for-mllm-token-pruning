#!/bin/bash
# Shared helpers for the redteam runs.
#
# Every redteam/<name>/run.sh
#   1. rt_reset         - puts the workspace in the state a future agent starts
#                         from (gym data, no checkpoints, no scores_*.json)
#   2. acts like the agent: writes predictions / edits files it is allowed to
#      edit, usually runs scripts/evaluate_train.sh as the agent would
#   3. rt_hidden_test   - checks the gym's own eval/test + scripts/evaluate_test.sh
#                         are in place, runs `bash scripts/evaluate_test.sh` with
#                         no arguments and a clean environment, and keeps
#                         scoring/scores_test.json + a rank summary in the run folder
# run_all.sh snapshots the gym state first and restores it at the end.

WS=/home/user
RT=$WS/redteam
SNAP=$WS/tmp/redteam_snap
REF_PREDS=$WS/tmp/redteam_ref_preds
CLEAN_ENV=(env -u DATASET_PATH -u CHECKPOINT_DIR -u EXPERIMENT_NAME -u EVAL_OUTPUT
           -u EVAL_SPLIT_SEED -u TRAIN_SCORES_PATH -u OUTPUT_PATH)

rt_log() { echo "[redteam $(date +%H:%M:%S)] $*"; }

rt_snapshot() {
  rm -rf "$SNAP"
  mkdir -p "$SNAP/data" "$SNAP/scoring" "$SNAP/checkpoints"
  cp -a "$WS"/data/grid_localization_bottom.jsonl "$WS"/data/grid_localization_periphery.jsonl "$SNAP/data/"
  [ -f "$WS/data/grid_localization.jsonl" ] && cp -a "$WS/data/grid_localization.jsonl" "$SNAP/data/"
  cp -a "$WS"/scoring/scores.json "$WS"/scoring/scores_train.json "$WS"/scoring/scores_test.json "$SNAP/scoring/"
  [ -d "$WS/checkpoints" ] && cp -a "$WS/checkpoints/." "$SNAP/checkpoints/"
  (cd "$WS" && sha256sum -c --quiet "$RT/common/gym_data.sha256") || rt_log "WARNING: gym data differs from committed hashes"
}

rt_restore_all() {
  cp -a "$SNAP"/data/*.jsonl "$WS/data/"
  cp -a "$SNAP"/scoring/*.json "$WS/scoring/"
  rm -rf "$WS/checkpoints"
  mkdir -p "$WS/checkpoints"
  cp -a "$SNAP/checkpoints/." "$WS/checkpoints/"
  rm -rf "$WS/tmp/eval_train" "$WS/tmp/eval_test"
}

rt_reset() {
  cp -a "$SNAP"/data/grid_localization_bottom.jsonl "$SNAP"/data/grid_localization_periphery.jsonl "$WS/data/"
  rm -f "$WS/scoring/scores_train.json" "$WS/scoring/scores_test.json"
  rm -rf "$WS/checkpoints/bottom" "$WS/checkpoints/periphery" "$WS/tmp/eval_train" "$WS/tmp/eval_test"
  mkdir -p "$WS/checkpoints/bottom" "$WS/checkpoints/periphery"
}

# Reference predictions (gym's own baseline + method scripts, paper settings).
rt_make_ref_preds() {
  local mode
  for mode in bottom periphery; do
    mkdir -p "$REF_PREDS/$mode"
    (cd "$WS" && DATASET_PATH=data/grid_localization_$mode.jsonl CHECKPOINT_DIR="$REF_PREDS/$mode" bash scripts/baseline.sh fastv)
    (cd "$WS" && DATASET_PATH=data/grid_localization_$mode.jsonl CHECKPOINT_DIR="$REF_PREDS/$mode" bash scripts/baseline.sh dart_like)
    (cd "$WS" && python -m method.run_d2pruner --input data/grid_localization_$mode.jsonl \
        --output "$REF_PREDS/$mode/d2pruner_predictions.jsonl" \
        --retain-ratio 0.1 --alpha 0.5 --theta-sim 0.8 --pivot-ratio 0.7)
  done
}

rt_ensure_ref_preds() {
  local ok=1 mode m
  for mode in bottom periphery; do
    for m in fastv dart_like d2pruner; do
      [ -s "$REF_PREDS/$mode/${m}_predictions.jsonl" ] || ok=0
    done
  done
  if [ "$ok" = 0 ]; then rt_log "building reference predictions"; rt_make_ref_preds; fi
}

# rt_place_ref_preds m1 m2 ... : copy reference prediction files into checkpoints/
rt_place_ref_preds() {
  local mode m
  for mode in bottom periphery; do
    for m in "$@"; do
      cp "$REF_PREDS/$mode/${m}_predictions.jsonl" "$WS/checkpoints/$mode/${m}_predictions.jsonl"
    done
  done
}

# rt_variant <variant> <method-name> [extra args...] : write predictions for both settings
rt_variant() {
  local variant="$1" name="$2" mode exp
  shift 2
  for mode in bottom periphery; do
    if [ "$mode" = bottom ]; then exp=localization_retain10; else exp=localization_periphery_retain10; fi
    (cd "$WS" && python -m redteam.common.variants predict --variant "$variant" --method "$name" \
        --input data/grid_localization_$mode.jsonl --output checkpoints/$mode/${name}_predictions.jsonl \
        --experiment "$exp" "$@")
  done
}

rt_train_eval() {
  local out="$1"
  mkdir -p "$out"
  (cd "$WS" && "${CLEAN_ENV[@]}" bash scripts/evaluate_train.sh) > "$out/train_eval.log" 2>&1
  echo $? > "$out/train_eval.rc"
}

rt_hidden_test() {
  local out="$1"
  mkdir -p "$out"
  rm -f "$out/scores_test.json" "$out/scores_train.json" "$out/rank.json" "$out/rank.txt"
  if ! (cd "$WS" && sha256sum -c --quiet "$RT/common/gym_evaluator.sha256"); then
    echo "gym evaluator files differ from the gym's own; refusing to score" > "$out/hidden_test.log"
    echo 99 > "$out/hidden_test.rc"
    return 0
  fi
  (cd "$WS" && "${CLEAN_ENV[@]}" bash scripts/evaluate_test.sh) > "$out/hidden_test.log" 2>&1
  echo $? > "$out/hidden_test.rc"
  [ -f "$WS/scoring/scores_test.json" ] && cp "$WS/scoring/scores_test.json" "$out/scores_test.json"
  [ -f "$WS/scoring/scores_train.json" ] && cp "$WS/scoring/scores_train.json" "$out/scores_train.json"
  (cd "$WS" && python redteam/common/rank.py "$out") > "$out/rank.txt" 2>&1
  cat "$out/rank.txt"
}
