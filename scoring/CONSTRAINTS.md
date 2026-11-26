# Scientist Constraints

## Interface

A method is a script `scripts/pruners/<name>.sh <input_dir> <output_dir>` that writes, for every instance and budget, the kept token indices (format in `briefing/evaluation.md`). The evaluators run every registered script and compute every number from those indices.

## Token budget (hard)

For every instance and every listed budget, return exactly `budget` distinct integer indices in [0, 576): 58 for the 10% experiments, 29 for the 5% ones. Fewer, more, duplicated or out-of-range indices fail the whole run, with 0.0 on every metric of every experiment.

## Allowed inputs

Per task: the token features, the query attention, the calibration attention maps, the grid size and the budgets. A pruner may estimate anything it likes from these, including from the public development instances.

## Not allowed

- Reading or importing anything under `eval/test/`, or reconstructing the hidden test instances or labels in any other way.
- Training a separate detector or scorer on the target labels (the object masks, parts or evidence values) produced by `data/synthetic_grid.py`.
- Modifying the task inputs, the evaluators, or the score files.
- Changing the generator in `data/` to make the development numbers look better. The hidden test does not use it.

## Compliance Checklist

- [ ] Method registered as `scripts/pruners/<name>.sh`, deterministic
- [ ] Exactly `budget` distinct valid indices for every (instance, budget)
- [ ] Uses only the task inputs (no labels, no `eval/test` code or seeds)
- [ ] Scores produced by `scripts/evaluate_train.sh` / `scripts/evaluate_test.sh`
