# Scientist Constraints

## Data

Use the provided generator settings and evaluation splits for `data/grid_localization_bottom.jsonl` and `data/grid_localization_periphery.jsonl`. Do not add extra samples, change the random seed, enlarge the grid, or evaluate on an easier target distribution when reporting either localization experiment.

## Token Budget

The submitted predictions for `localization_retain10` must retain 10% of visual tokens on average. Keeping more tokens directly weakens the paper's compression claim.

## Evaluation

Use `scripts/evaluate.sh` without modifying metric definitions. Prediction files must contain selected token indices only; the evaluator must not receive hidden target labels from the method.

## Compliance Checklist

- [ ] Uses the same generated `data/grid_localization_bottom.jsonl` and `data/grid_localization_periphery.jsonl` settings
- [ ] Average retained-token ratio is 10%
- [ ] Metrics are produced by `scripts/evaluate.sh`
- [ ] Method predictions do not include target labels or ground-truth boxes
