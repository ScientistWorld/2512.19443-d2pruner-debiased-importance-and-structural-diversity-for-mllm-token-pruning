# Progress

> **Iteration 11 (hardening) supersedes the results below.** The benchmark, metrics, evaluators and method interface were rebuilt; see `HARDENING.md` for the current design, scores and shortcut audit. The sections after the separator describe the pre-hardening gym (iterations 1-10) and are kept for history.

## Current state (iteration 11)

- The paper's method is restored to the paper's pivot stage (`method/d2pruner.py`). It estimates its positional prior from calibration maps.
- The benchmark is a cluttered synthetic 24 x 24 visual-token task with two bias families. Budgets are exactly 10% and 5%. Metrics: `loc_acc`, `box_iou`, `part_recall`, `evidence_recall`.
- The hidden test is drawn inside `eval/test` and runs every registered pruner. Failures score the worst value everywhere.
- Hidden-test reference (d2pruner, 10% bottom / periphery): `loc_acc` 0.926 / 0.923, `evidence_recall` 0.661 / 0.662. FastV: 0.558 / 0.497. DivPrune: 0.737 / 0.717.
- Paper ablations, rank vs reference: DI-only −0.37, no debiasing −0.34. Better variants: up to +0.06.

---

## What Works

The paper has been analyzed and a faithful D2Pruner core implementation is in `method/d2pruner.py`. The implementation follows the paper's relative attention formula, semantic/spatial graph construction, thresholded adjacency, pivot selection, and greedy neighbor exclusion.

The reusable benchmark is a synthetic token-grid localization task in `data/synthetic_grid.py`. It preserves the paper's central failure mode: raw attention is corrupted by positional bias, while a multi-component target region is small and must be covered under a 10% token budget.

Continuation audit on 2026-05-29 confirmed that the implementation is not a surrogate, `eval/` does not import from `method/`, `scripts/evaluate.sh` works standalone, and `python validate.py --compare` passes.

Packaging audit on 2026-05-29 found that the optional evaluator tests need `pytest`; `environment/setup.sh` now installs it and `scripts/run.sh` runs the tests in the packaged CPU job.

Documentation audit also refreshed `DESIGN_NOTES.md` to match the current four-metric train/test evaluator; old notes referenced removed anti-shortcut metrics and absent score files.

Final verification on 2026-05-29 confirmed the workspace is ready for gym use at `core_claim_plus`. The final pass tightened method-agnostic documentation and made `scripts/evaluate.sh` more robust to compatible prediction artifacts under `checkpoints/`.

## Results

The corrected CPU test jobs completed successfully and `python validate.py --compare` passed. On the bottom-bias synthetic localization benchmark, D2Pruner preserved all target components under the same 10.07% retained-token budget used by the baselines:

- `d2pruner`: `hit_rate=1.000`, `object_token_recall=1.000`, `retain_ratio=0.1007`, `flops_ratio_est=0.0101`
- `fastv`: `hit_rate=0.442`, `object_token_recall=0.467`, `retain_ratio=0.1007`, `flops_ratio_est=0.0101`
- `dart_like`: `hit_rate=0.408`, `object_token_recall=0.461`, `retain_ratio=0.1007`, `flops_ratio_est=0.0101`

On the periphery-bias extension, D2Pruner also preserved all target components while the baselines dropped substantially:

- `d2pruner`: `hit_rate=1.000`, `object_token_recall=1.000`, `retain_ratio=0.1007`, `flops_ratio_est=0.0101`
- `fastv`: `hit_rate=0.658`, `object_token_recall=0.581`, `retain_ratio=0.1007`, `flops_ratio_est=0.0101`
- `dart_like`: `hit_rate=0.675`, `object_token_recall=0.575`, `retain_ratio=0.1007`, `flops_ratio_est=0.0101`

An earlier CPU test job also executed D2Pruner and wrote predictions/scores, reaching `method_runs`, but failed validation because a diagnostic DI-only ablation prediction was included in `scores.json` without a corresponding paper-number reference entry.

Observed diagnostic numbers from that earlier failed run:

- `d2pruner`: `hit_rate=1.0`, `object_token_recall=0.776`, `retain_ratio=0.1007`
- `fastv`: `hit_rate=0.447`, `object_token_recall=0.349`, `retain_ratio=0.1007`
- `dart_like`: `hit_rate=0.473`, `object_token_recall=0.338`, `retain_ratio=0.1007`

## Remaining

The packaged environment reaches `core_claim_plus`. Higher milestones beyond that would require adding real MLLM integration on RefCOCO-family data or the general-understanding benchmark suite.

## Issues

The full paper evaluation uses multiple 7B-8B MLLMs and many benchmark suites. This reproduction uses a controlled substitute benchmark for the first milestone and documents the scale/data deviation. The first job's only hard failure was a scoring-schema mismatch, not an algorithm runtime error; the corrected job passed validation.

The first periphery-bias extension passed validation, but the split was not stringent enough because target components could be sampled near the biased periphery. The generator now keeps periphery-bias targets away from the image border so raw-attention pruning is tested against the intended failure mode.

The diversity baseline in code is a simple feature-diversity pruner, not a faithful implementation of DART. Its reference entry is therefore mapped to the paper's DivPrune 10% InternVL localization result (`40.65%`) rather than DART's `22.15%`, avoiding an invalid paper-consistency comparison.

## Deviations from Paper

- Paper: evaluates on LLaVA-1.5-7B, LLaVA-NeXT-7B, Qwen2.5-VL-7B, and InternVL-2.5-8B across general understanding and RefCOCO-family localization benchmarks.
- Reproduction: first milestone uses a synthetic token-grid localization benchmark with generated hidden states, raw attention, component annotations, and bias priors.
- Reason: the complete benchmark matrix requires large model downloads and extensive evaluation harnesses. The synthetic benchmark preserves the paper's algorithmic setting and central claim while keeping the environment reusable within the available budget.
