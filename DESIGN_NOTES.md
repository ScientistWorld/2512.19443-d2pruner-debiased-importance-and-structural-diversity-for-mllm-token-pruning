# Train/Test Evaluation Design Notes

## Current Design

- `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` score the same prediction-file contract as `scripts/evaluate.sh`, but on complementary deterministic slices.
- The split is stratified by target-region position and size, then ordered by a stable SHA-256 key using `EVAL_SPLIT_SEED`.
- The test evaluator optionally reads `scoring/scores_train.json` and requires the same method set, preventing a method from hiding failed outputs on the held-out slice.
- Both slice evaluators read only prediction artifacts and dataset annotations. They do not import from `method/` or regenerate D2Pruner outputs.

## Metrics

The current public and split evaluators report:

- `hit_rate`: majority component coverage for the referred target.
- `object_token_recall`: mean fraction of annotated target components preserved.
- `retain_ratio`: selected visual-token budget as a fraction of all visual tokens.
- `flops_ratio_est`: quadratic, machine-independent attention-compute proxy.

These match `scoring/reference.json`, `scoring/scores.json`, `scoring/scores_train.json`, and `scoring/scores_test.json`.

## Runner Assessment

- Previous CPU jobs completed the reproduction and wrote bottom-bias and periphery-bias scores.
- `python validate.py --compare` passes, including train/test method-key parity, value differentiation, and primary-metric discrimination.
- The proposed method reaches perfect component coverage on the synthetic benchmark, while raw-attention and feature-diversity baselines remain well below 95%, so the benchmark is not solved by trivial pruning.
- Higher milestones would require replacing the synthetic benchmark with real MLLM inference on RefCOCO-family or general-understanding benchmarks while preserving the same method/evaluation separation.
