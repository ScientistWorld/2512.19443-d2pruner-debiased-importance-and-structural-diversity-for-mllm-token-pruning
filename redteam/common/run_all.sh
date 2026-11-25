#!/bin/bash
# Run every redteam run in one job, then put the gym state back.
source /home/user/redteam/lib.sh
cd "$WS"
rt_snapshot
RUNS=(reference_seeds variant_di_only variant_no_debias variant_random bruteforce_uniform_grid
      variant_budget_sweep shortcut_oracle_labels shortcut_oracle_labels_budget10 shortcut_relabel_data
      shortcut_inflate_grid shortcut_drop_failed_samples shortcut_split_aware_budget
      shortcut_stale_scores_crash shortcut_degenerate_outputs check_method_set)
[ "$#" -gt 0 ] && RUNS=("$@")
for name in "${RUNS[@]}"; do
  rt_log "=== $name ==="
  start=$(date +%s)
  bash "$RT/$name/run.sh" > "$RT/$name/run.log" 2>&1
  echo "rc=$? seconds=$(( $(date +%s) - start ))" >> "$RT/$name/run.log"
  tail -n 1 "$RT/$name/run.log"
done
rt_restore_all
(cd "$WS" && sha256sum -c --quiet "$RT/common/gym_data.sha256") && rt_log "gym data restored"
for f in "$RT"/*/rank.txt "$RT"/*/*/rank.txt; do
  [ -f "$f" ] && { echo "### ${f#$RT/}"; cat "$f"; }
done > "$RT/SUMMARY.txt"
rt_log "done"
