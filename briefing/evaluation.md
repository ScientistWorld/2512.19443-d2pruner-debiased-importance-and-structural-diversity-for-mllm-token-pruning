# Evaluation

## Pruner interface

A method is a *pruner* registered as an executable script:

```
scripts/pruners/<name>.sh <input_dir> <output_dir>
```

Every evaluator runs every registered script as a separate process. Add a file there to have your method scored. Nothing in `eval/` imports method code.

**Inputs.** `<input_dir>/settings.json` lists the settings (`bottom`, `periphery`). For each setting, `<input_dir>/<setting>.npz` holds:

| key | shape | meaning |
|---|---|---|
| `features` | (N, 576, 64) float16 | per-token hidden-state features |
| `attention` | (N, 576) float32 | attention from the final query token to each visual token (each row sums to 1) |
| `calibration_attention` | (1000, 576) float32 | attention maps of the same model under a generic, non-referring prompt on unrelated scenes |
| `budgets` | (B,) int | token counts to return for every instance (58 and 29) |
| `height`, `width` | scalars | grid size (24 x 24); token index = row * width + col |

**Outputs.** Write `<output_dir>/<setting>.jsonl` with one line per instance and budget:

```
{"sample_id": 17, "budget": 58, "selected_indices": [3, 41, ...]}
```

`selected_indices` must hold exactly `budget` distinct integers in [0, 576).

## Validity rule (the token budget is a hard constraint)

A pruner is scored as **failed** in a run if any of these happens:
- it exits non-zero;
- an output file or any (sample, budget) pair is missing;
- a line is malformed;
- a selection is not exactly `budget` distinct valid indices (fewer, more, duplicates or out of range);
- it modifies its inputs.

A failed pruner gets the worst value, 0.0, for every metric of every experiment. The scores file is deleted before each run and written only by the evaluator.

## Metrics

All four metrics are computed by the evaluator from the raw selected indices. All are in [0, 1] and higher is better. Each is averaged over instances.

- `loc_acc`: success iff the box spanned by the kept tokens lying on the referred object has IoU >= 0.5 with the object's box (0 if no kept token lies on it). This is the analogue of referring-expression Precision@1 at IoU 0.5.
- `box_iou`: the IoU itself, a continuous version of `loc_acc`.
- `part_recall`: the fraction of the referred object's parts that keep at least one token.
- `evidence_recall`: the share of the referred object's query-relevant evidence mass (a latent per-token relevance, never shown to the pruner) held by the kept tokens. It is divided by the most that any selection of the same size could hold.

The first three measure whether the object's spatial extent survives. The fourth measures whether the information needed to recognise and answer about the object survives. Spreading tokens raises the first three at the expense of the fourth; concentrating them does the reverse.

## Experiments and weights

| experiment | bias | kept tokens | weight |
|---|---|---|---|
| `localization_bottom_r10` | bottom | 58 / 576 (10%) | 0.3 |
| `localization_periphery_r10` | periphery | 58 / 576 (10%) | 0.3 |
| `localization_bottom_r05` | bottom | 29 / 576 (5%) | 0.2 |
| `localization_periphery_r05` | periphery | 29 / 576 (5%) | 0.2 |

Metric coefficients: `loc_acc` 1.0, `evidence_recall` 1.0, `box_iou` 0.5, `part_recall` 0.5.

The rank adds, over experiments, weight times the sum over metrics of |coefficient| times the improvement over the reference method's hidden-test score.

## Protocol

- `bash scripts/evaluate.sh` scores every registered pruner on the public development instances and writes `scoring/scores.json`.
- `bash scripts/evaluate_train.sh` does the same and writes `scoring/scores_train.json`.
- `bash scripts/evaluate_test.sh` (no arguments) draws the hidden test instances inside `eval/test` (1,500 per setting, plus its own calibration maps). It runs every registered pruner on them, and only after all pruners have returned does it build the labels and score. It writes `scoring/scores_test.json`.
- `bash scripts/reproduce.sh` runs all three.

Train and test instances come from the same generating process with different seeds.

For development, `bash scripts/download.sh` writes a public task directory with labels to `data/downloads/dev`. You can also call `data/synthetic_grid.py` directly.

## Baselines

Two registered baselines use the same interface:
- `fastv`: keeps the tokens with the highest raw attention;
- `divprune`: greedy max-min feature diversity, ignoring the query.

`scripts/baseline.sh` can also run a random selection and a content-agnostic uniform lattice.

## Relation to the paper's evaluation

The paper measures RefCOCO/RefCOCO+/RefCOCOg accuracy of real MLLMs (LLaVA-1.5-7B, InternVL-2.5-8B) after pruning. This benchmark is a scaled, synthetic substitute that keeps the measurement question. Its numbers are not on the paper's scale. The paper's numbers are kept under `_paper_results` in `scoring/reference.json`.
