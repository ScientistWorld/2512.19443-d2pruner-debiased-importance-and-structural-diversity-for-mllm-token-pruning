# Progress

## What Works

The paper has been analyzed and a faithful D2Pruner core implementation is in `method/d2pruner.py`. The implementation follows the paper's relative attention formula, semantic/spatial graph construction, thresholded adjacency, pivot selection, and greedy neighbor exclusion.

The reusable benchmark is a synthetic token-grid localization task in `data/synthetic_grid.py`. It preserves the paper's central failure mode: raw attention is corrupted by positional bias, while the target region is small and must be preserved under a 10% token budget.

## Results

No reproduced numbers have been accepted yet. Local static validation passes, but local execution could not run because the login-node Python environment lacks NumPy. NumPy is listed in `environment/setup.sh`, so the next CPU job will run the full pipeline in the container.

## Remaining

Run `scripts/run.sh` in a compute job, inspect `scoring/scores.json`, and update the milestone if D2Pruner runs end-to-end and outperforms the baselines on the localization benchmark.

## Issues

The full paper evaluation uses multiple 7B-8B MLLMs and many benchmark suites. This reproduction uses a controlled substitute benchmark for the first milestone and documents the scale/data deviation.

## Deviations from Paper

- Paper: evaluates on LLaVA-1.5-7B, LLaVA-NeXT-7B, Qwen2.5-VL-7B, and InternVL-2.5-8B across general understanding and RefCOCO-family localization benchmarks.
- Reproduction: first milestone uses a synthetic token-grid localization benchmark with generated hidden states, raw attention, and bias priors.
- Reason: the complete benchmark matrix requires large model downloads and extensive evaluation harnesses. The synthetic benchmark preserves the paper's algorithmic setting and central claim while keeping the environment reusable within the available budget.
