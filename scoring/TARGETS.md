# Evaluation Targets

Every target below is an experiment in `scoring/reference.json` and in `scoring/scores_{train,test}.json`. All are produced by `bash scripts/evaluate_test.sh` (hidden test) and `bash scripts/evaluate_train.sh` (train side).

## Primary: localization_bottom_r10 (weight 0.3)

Referring localization after keeping exactly 58 of 576 visual tokens, under a bottom-heavy attention bias.
- **Primary metric**: `loc_acc` (higher is better; kept tokens on the object span a box with IoU >= 0.5)
- **Metrics**: `evidence_recall` (coef 1.0), `box_iou` (0.5), `part_recall` (0.5)
- **Reference (d2pruner, hidden test)**: loc_acc 0.926, box_iou 0.827, part_recall 0.921, evidence_recall 0.661

## Primary: localization_periphery_r10 (weight 0.3)

Same, under a periphery-heavy attention bias.
- **Reference**: loc_acc 0.923, box_iou 0.826, part_recall 0.915, evidence_recall 0.662

## Stress: localization_bottom_r05 (weight 0.2)

Exactly 29 of 576 tokens under the bottom-heavy bias.
- **Reference**: loc_acc 0.531, box_iou 0.546, part_recall 0.688, evidence_recall 0.636

## Stress: localization_periphery_r05 (weight 0.2)

Exactly 29 of 576 tokens under the periphery-heavy bias.
- **Reference**: loc_acc 0.580, box_iou 0.564, part_recall 0.690, evidence_recall 0.622

## Constraint (all experiments)

The token budget is a hard constraint, not a scored metric. Each (instance, budget) selection must be exactly `budget` distinct valid indices. Any violation, crash, missing output or input modification scores the pruner 0.0 on every metric of every experiment. Within each experiment, `evidence_recall` (keeping the most informative tokens) and the extent metrics (`loc_acc`, `box_iou`, `part_recall`) pull in opposite directions. Neither side can be maximised alone without losing the other.
