# Evaluation

## Metrics

`hit_rate` is the fraction of samples where the retained tokens preserve enough target evidence for localization. For datasets with component annotations, this requires retaining at least a majority of target components; otherwise it falls back to any overlap with the target region. `object_token_recall` measures target-region coverage: for component annotations, it is the average fraction of target components with at least one retained token; otherwise it falls back to the fraction of target-region tokens retained. `retain_ratio` is the fraction of all visual tokens kept, and `flops_ratio_est` is the squared retained-token ratio, a model-independent proxy for self-attention prefill FLOPs.

Higher `hit_rate` and `object_token_recall` are better. Lower `retain_ratio` and `flops_ratio_est` are better when accuracy is maintained.

## Baselines and Targets

The benchmark includes simple reference pruners with the same output format as any submitted method. The reference target is the paper's 10% retained-token localization result on InternVL-2.5-8B across RefCOCO, RefCOCO+, and RefCOCOg.

This reproduction uses a controlled synthetic token-grid localization benchmark because the complete paper evaluation requires several 7B-8B MLLMs and many external benchmark suites. The replacement keeps the same measurement question: whether aggressive token pruning preserves all parts of a small referred region under a strong positional attention bias.

## Evaluation Protocol

Run `bash scripts/reproduce.sh` to generate the bottom-bias and periphery-bias benchmark data, produce baseline and method predictions, and write `scoring/scores.json`. Run `bash scripts/evaluate.sh` to rescore existing prediction files under `checkpoints/bottom/*_predictions.jsonl` using the bottom-bias split by default, or set `DATASET_PATH`, `CHECKPOINT_DIR`, and `EXPERIMENT_NAME` to evaluate a specific split.
