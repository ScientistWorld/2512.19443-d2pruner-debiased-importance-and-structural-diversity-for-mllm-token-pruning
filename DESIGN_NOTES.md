# Train/Test Evaluation Design Notes (after hardening, iteration 11)

## Interface
- A method is a registered script `scripts/pruners/<name>.sh <input_dir> <output_dir>`. Every evaluator runs every registered script as a separate process. `eval/` never imports `method/`.
- Inputs per setting: token features, query attention, generic-prompt calibration maps, budgets, grid size. Output: exact-size index lists per (instance, budget).

## Train side (`scripts/evaluate_train.sh`, `eval/train/train_eval.py`)
- Public instances from `data/synthetic_grid.py` with its public train seeds: 500 per setting, plus 1,000 calibration maps per setting.
- `scripts/evaluate.sh` runs the same protocol and writes `scoring/scores.json`.

## Hidden test (`scripts/evaluate_test.sh`, `eval/test/hidden_test.py`)
- `eval/test/generator.py` is a frozen copy of the generating process, with its own seeds: 1,500 instances and 1,000 calibration maps per setting, drawn in memory.
- Only the pruner inputs are written to `tmp/hidden_test/inputs`. The labels (object parts, box, latent evidence) are rebuilt after every pruner has returned.
- The input digest is checked after each pruner, and tampering fails that pruner.
- `scoring/scores_test.json` is deleted first and written once, at the end, by the evaluator.
- Validity: exactly `budget` distinct valid indices for every (instance, budget), exit code 0, all pairs present. Anything else gives 0.0 on every metric of every experiment.
- `eval/train` and `eval/test` share no code.

## Metrics (all from the raw indices)
`loc_acc`, `box_iou`, `part_recall`, `evidence_recall`; see `briefing/evaluation.md`. Experiments: {bottom, periphery} x {10%, 5%}, with weights 0.3/0.3/0.2/0.2.

## Determinism
All registered pruners are deterministic, and hidden-test reruns are byte-identical.
