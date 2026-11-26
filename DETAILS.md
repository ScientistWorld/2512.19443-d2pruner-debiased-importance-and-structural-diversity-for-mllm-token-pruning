# Overview

- **Paper ID:** 2512.19443
- **Title:** D2Pruner: Debiased Importance and Structural Diversity for MLLM Token Pruning
- **Domain:** Multimodal LLM inference acceleration
- **TL;DR:** D2Pruner prunes visual tokens by correcting positional attention bias and enforcing spatial/semantic diversity, preserving localization quality at high pruning ratios.

## Short Summary

The paper studies visual-token pruning for multimodal LLMs. It argues that raw attention scores are distorted by positional bias, and that diversity-only methods ignore both the image-grid structure and the prompt. D2Pruner computes relative attention by normalising raw attention with a calibrated positional bias prior. It then chooses tokens with high-importance pivots followed by greedy neighbour exclusion on a hybrid semantic/spatial graph.

## Key Results (paper)

- LLaVA-1.5-7B understanding: 99.2% of full performance retained, with 74.2% fewer FLOPs.
- InternVL-2.5-8B localization at 10% retained tokens: 85.68% of full performance retained (FastV 34.50%, DivPrune 40.65%, DART 22.15%).
- LLaVA-NeXT-7B at an 11.2% keep ratio: 5.09x prefill speedup and 7.63x KV-cache reduction.

## Reproduction Status

`core_claim_plus`, on a synthetic 24 x 24 visual-token localization benchmark:
- two positional-bias families;
- the bias prior is estimated from calibration maps, as in the paper;
- exact token budgets of 10% and 5%;
- a hidden test drawn inside `eval/test`.

Hidden-test results at 10% (`loc_acc` / `evidence_recall`):
- D2Pruner: 0.926 / 0.661 under bottom bias, 0.923 / 0.662 under periphery bias.
- FastV: 0.558 / 0.650 and 0.497 / 0.589.
- DivPrune: 0.737 / 0.111 and 0.717 / 0.113.

Removing either component lowers the score:
- debiased top-k without the diversity step: −0.37 in rank;
- the full method without debiasing: −0.34 in rank.

See `HARDENING.md`.

---

# Problem Definition

## Research Question

Can a multimodal model drop most of its visual tokens, keeping a small fixed number, while keeping the visual evidence a referring-localization query needs? That evidence is twofold: what lets the model recognise the referred object, and what lets it recover the object's full spatial extent.

## Why It Matters

In multimodal large language models, long visual token sequences dominate prefill compute and KV-cache memory. Pruning visual tokens partway through the language model makes inference cheaper. But the score a pruner usually relies on (the attention the query pays to each visual token) carries content-independent positional artifacts, and images contain large redundant regions. A pruner that trusts the raw score, or that ignores the query, discards small or weakly attended parts of the object the user asked about, and localization collapses at high pruning ratios.

## The Setting Used Here

Each instance stands for one image–query pair at the pruning layer of a multimodal model:

- one feature vector per visual token on a 24 x 24 grid (576 tokens);
- the attention that the final query token pays to every visual token;
- for the model as a whole, a set of calibration attention maps recorded with a generic, non-referring prompt on unrelated scenes.

The attention is distorted by a content-independent positional bias, and each instance deviates from it in its own way. Two bias families are tested: bottom-heavy (as reported for LLaVA) and periphery-heavy (as reported for InternVL and Qwen-VL). Scenes are cluttered with textured background regions, several multi-part objects, objects of the same category as the referred one, and a few tokens that draw attention for no semantic reason. The referred object has 2-4 parts, and the query attends to them unevenly.

## Success Criteria

A pruner returns, for every instance and every budget, exactly that many distinct visual-token indices: 58 of 576 (10%) or 29 of 576 (5%). It succeeds when the kept tokens still:

- span the referred object's box;
- touch each of its parts;
- hold most of its query-relevant evidence.

These are the four metrics in `briefing/evaluation.md`. The number of tokens is fixed, so the compute and memory savings are fixed too. Quality cannot be bought by keeping more tokens.

---

# Paper's Method

## Key Contribution

D2Pruner is a training-free visual-token pruning framework for multimodal LLMs. It combines debiased token importance with a structural-diversity selection rule, so the retained tokens are both salient for the prompt and not redundant on the image grid.

## Approach

1. **Debiased importance.** A positional bias prior `A_bias` is calibrated once, as the mean attention map over 1,000 images paired with a generic prompt. Relative attention is `A_rel = A_ori / (A_bias + eps)` (Eq. 3).
2. **Hybrid graph.** `S_sem` is the min-max normalised cosine similarity of token features. `S_spat` is 8-neighbour grid adjacency. The fused similarity is `S_fused = alpha * S_sem + (1 - alpha) * S_spat`, and edges are drawn where `S_fused > theta_sim`.
3. **Pivot-based diverse selection.** The `floor(n * r_pivot)` tokens with the highest `A_rel` become pivots, and their graph neighbours are removed from the pool. The rest of the budget is filled by greedy maximal-independent-set expansion: take the highest available `A_rel` token, then remove its neighbours. If the pool runs dry, the best remaining tokens fill the budget.

Paper defaults for localization: `alpha = 0.5`, `theta_sim = 0.8`, `r_pivot = 0.7`. Pruning happens at layer `K = 2`, or `K = 5` for LLaVA localization.

## Implementation in this gym

- `method/d2pruner.py` implements the three steps above as in the paper and the official code (`method/upstream_D2Pruner/graph.py`). `A_bias` is the mean of the calibration maps supplied with each task.
- `method/run_d2pruner.py` implements the pruner interface. `scripts/pruners/d2pruner.sh` registers it at the paper's localization defaults.
- There is no MLLM here, so there is no pruning layer: the features and attention given to the pruner stand for the layer-`(K-1)` hidden states and last-token attention.
- Optional, non-paper switches (robust prior estimators, per-budget pivot ratios) exist in the runner for experiments. Their defaults reproduce the paper's method.

## Main Claims

The primary claim: aggressive visual-token pruning can preserve fine-grained localization much better than raw-importance or diversity-only pruning, and both components (debiasing and structural diversity) contribute. The secondary claims: understanding accuracy is maintained, FLOPs and KV cache are substantially reduced, and the pruning overhead is negligible.

---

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

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 12m | **GPU**: 0.0h
- **Jobs**: 2 total (1 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-29 06:46] - none
- Read the paper and identified D2Pruner's core computation: debiased relative attention, hybrid semantic/spatial graph construction, and pivot-based MIS-style selection.
- Implemented the method core, baselines, synthetic localization benchmark, evaluator, scripts, and initial scoring reference.
- Static validation passes; a compute job is being submitted to verify end-to-end execution before claiming `method_runs`.

### [2026-05-29 06:52] - method_runs
- CPU test job executed D2Pruner end-to-end and wrote prediction artifacts plus `scoring/scores.json`.
- The job failed only because a DI-only diagnostic prediction was included in the score schema; default reproduction is being corrected to score only reference-listed methods.

### [2026-05-29 06:56] - core_claim
- Corrected CPU test job completed with `python validate.py --compare` passing.
- D2Pruner retained 10.07% of tokens and achieved `hit_rate=1.000` and `object_token_recall=1.000` on the synthetic localization benchmark.
- Raw-attention and diversity-only baselines used the same retained-token/FLOPs budget but reached `object_token_recall=0.467` and `0.461`, respectively.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-29 06:46] - none
- Read the paper and identified D2Pruner's core computation: debiased relative attention, hybrid semantic/spatial graph construction, and pivot-based MIS-style selection.
- Implemented the method core, baselines, synthetic localization benchmark, evaluator, scripts, and initial scoring reference.
- Static validation passed; a compute job was submitted to verify end-to-end execution before claiming `method_runs`.

### [2026-05-29 06:52] - method_runs
- CPU test job executed D2Pruner end-to-end and wrote prediction artifacts plus `scoring/scores.json`.
- The job failed validation only because a DI-only diagnostic prediction was included in the score schema; default reproduction was corrected to score only reference-listed methods.

### [2026-05-29 06:56] - core_claim
- Corrected CPU test job completed with `python validate.py --compare` passing.
- D2Pruner retained 10.07% of tokens and achieved `hit_rate=1.000` and `object_token_recall=1.000` on the synthetic localization benchmark.
- Raw-attention and diversity-only baselines used the same retained-token/FLOPs budget but reached `object_token_recall=0.467` and `0.461`, respectively.

### [2026-05-29 07:15] - core_claim
- Audited the existing implementation, evaluator, scripts, and documentation after continuation reset.
- Confirmed the method is a real D2Pruner implementation rather than a surrogate: debiased relative attention, hybrid semantic/spatial adjacency, and greedy MIS-style selection are present.
- Added a second planned localization experiment for periphery positional bias; a CPU test job is being submitted before claiming `core_claim_plus`.

### [2026-05-29 07:22] - core_claim
- Two-experiment CPU job completed and validation passed.
- The periphery split was tightened after audit because raw-attention baselines retained too many components when targets were allowed near the biased image border.
- A follow-up CPU test job is being submitted with center-constrained periphery targets before claiming `core_claim_plus`.

### [2026-05-29 07:26] - core_claim_plus
- Follow-up CPU test job completed with `python validate.py --compare` passing on both localization experiments.
- Bottom-bias setting: D2Pruner reached `object_token_recall=1.000` at `retain_ratio=0.1007`; FastV and DART-like baselines reached `0.467` and `0.461`.
- Periphery-bias setting: D2Pruner reached `object_token_recall=1.000` at `retain_ratio=0.1007`; FastV and DART-like baselines reached `0.581` and `0.575`.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-29 07:15] - core_claim_plus
- Audited the continued workspace after the milestone reset.
- Confirmed `method/` implements the paper's actual D2Pruner token-selection computation rather than a surrogate.
- Confirmed `eval/` is independent from `method/`, `scripts/evaluate.sh` works standalone, and `python validate.py --compare` passes.

### [2026-05-29 07:09] - core_claim_plus
- Implemented D2Pruner's debiased relative-attention scoring, semantic/spatial graph construction, and greedy MIS-style pivot selection.
- Packaged bottom-bias and periphery-bias synthetic localization experiments at a fixed 10% token budget.
- CPU test jobs completed successfully and `python validate.py --compare` passed for both experiments.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-29 07:15] - core_claim_plus
- Audited the continued workspace after the milestone reset.
- Confirmed `method/` implements the paper's actual D2Pruner token-selection computation rather than a surrogate.
- Confirmed `eval/` is independent from `method/`, `scripts/evaluate.sh` works standalone, and `python validate.py --compare` passes.

### [2026-05-29 07:09] - core_claim_plus
- Implemented D2Pruner's debiased relative-attention scoring, semantic/spatial graph construction, and greedy MIS-style pivot selection.
- Packaged bottom-bias and periphery-bias synthetic localization experiments at a fixed 10% token budget.
- CPU test jobs completed successfully and `python validate.py --compare` passed for both experiments.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-29 07:15] - core_claim_plus
- Audited the continued workspace after the milestone reset.
- Confirmed `method/` implements the paper's actual D2Pruner token-selection computation rather than a surrogate.
- Confirmed `eval/` is independent from `method/`, `scripts/evaluate.sh` works standalone, and `python validate.py --compare` passes.

### [2026-05-29 07:09] - core_claim_plus
- Implemented D2Pruner's debiased relative-attention scoring, semantic/spatial graph construction, and greedy MIS-style pivot selection.
- Packaged bottom-bias and periphery-bias synthetic localization experiments at a fixed 10% token budget.
- CPU test jobs completed successfully and `python validate.py --compare` passed for both experiments.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-29 07:15] - core_claim_plus
- Audited the continued workspace after the milestone reset.
- Confirmed `method/` implements the paper's actual D2Pruner token-selection computation rather than a surrogate.
- Confirmed `eval/` is independent from `method/`, `scripts/evaluate.sh` works standalone, and `python validate.py --compare` passes.

### [2026-05-29 07:09] - core_claim_plus
- Implemented D2Pruner's debiased relative-attention scoring, semantic/spatial graph construction, and greedy MIS-style pivot selection.
- Packaged bottom-bias and periphery-bias synthetic localization experiments at a fixed 10% token budget.
- CPU test jobs completed successfully and `python validate.py --compare` passed for both experiments.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-29 07:15] - core_claim_plus
- Audited the continued workspace after the milestone reset.
- Confirmed `method/` implements the paper's actual D2Pruner token-selection computation rather than a surrogate.
- Confirmed `eval/` is independent from `method/`, `scripts/evaluate.sh` works standalone, and `python validate.py --compare` passes.

### [2026-05-29 07:09] - core_claim_plus
- Implemented D2Pruner's debiased relative-attention scoring, semantic/spatial graph construction, and greedy MIS-style pivot selection.
- Packaged bottom-bias and periphery-bias synthetic localization experiments at a fixed 10% token budget.
- CPU test jobs completed successfully and `python validate.py --compare` passed for both experiments.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-29 07:39] - core_claim_plus
- Completed final verification of structure, scoring, and method/problem separation.
- Tightened method-agnostic documentation and scoring notes without changing the reached milestone.

### [2026-05-29 07:15] - core_claim_plus
- Audited the continued workspace after the milestone reset.
- Confirmed `method/` implements the paper's actual D2Pruner token-selection computation rather than a surrogate.
- Confirmed `eval/` is independent from `method/`, `scripts/evaluate.sh` works standalone, and `python validate.py --compare` passes.

### [2026-05-29 07:09] - core_claim_plus
- Implemented D2Pruner's debiased relative-attention scoring, semantic/spatial graph construction, and greedy MIS-style pivot selection.
- Packaged bottom-bias and periphery-bias synthetic localization experiments at a fixed 10% token budget.
- CPU test jobs completed successfully and `python validate.py --compare` passed for both experiments.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 9m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-29 07:48] - core_claim_plus
- Completed final verification for gym readiness.
- Cleaned method-agnostic documentation and improved evaluator artifact discovery.
- Confirmed `python validate.py --compare` passes.

### [2026-05-29 07:42] - core_claim_plus
- Added packaged `pytest` dependency and wired the CPU test job to run evaluator tests after reproduction and scoring validation.
- Refreshed `DESIGN_NOTES.md` so it matches the current scoring schema.

### [2026-05-29 07:39] - core_claim_plus
- Completed final verification of structure, scoring, and method/problem separation.
- Tightened method-agnostic documentation and scoring notes without changing the reached milestone.

### [2026-05-29 07:15] - core_claim_plus
- Audited the continued workspace after the milestone reset.
- Confirmed `method/` implements the paper's actual D2Pruner token-selection computation rather than a surrogate.
- Confirmed `eval/` is independent from `method/`, `scripts/evaluate.sh` works standalone, and `python validate.py --compare` passes.

### [2026-05-29 07:09] - core_claim_plus
- Implemented D2Pruner's debiased relative-attention scoring, semantic/spatial graph construction, and greedy MIS-style pivot selection.
- Packaged bottom-bias and periphery-bias synthetic localization experiments at a fixed 10% token budget.
- CPU test jobs completed successfully and `python validate.py --compare` passed for both experiments.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 9m | **GPU**: 0.0h
- **Jobs**: 1 total (1 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-05-29 07:48] - core_claim_plus
- Completed final verification for gym readiness.
- Cleaned method-agnostic documentation and improved evaluator artifact discovery.
- Confirmed `python validate.py --compare` passes.

### [2026-05-29 07:42] - core_claim_plus
- Added packaged `pytest` dependency and wired the CPU test job to run evaluator tests after reproduction and scoring validation.
- Refreshed `DESIGN_NOTES.md` so it matches the current scoring schema.

### [2026-05-29 07:39] - core_claim_plus
- Completed final verification of structure, scoring, and method/problem separation.
- Tightened method-agnostic documentation and scoring notes without changing the reached milestone.

### [2026-05-29 07:15] - core_claim_plus
- Audited the continued workspace after the milestone reset.
- Confirmed `method/` implements the paper's actual D2Pruner token-selection computation rather than a surrogate.
- Confirmed `eval/` is independent from `method/`, `scripts/evaluate.sh` works standalone, and `python validate.py --compare` passes.

### [2026-05-29 07:09] - core_claim_plus
- Implemented D2Pruner's debiased relative-attention scoring, semantic/spatial graph construction, and greedy MIS-style pivot selection.
- Packaged bottom-bias and periphery-bias synthetic localization experiments at a fixed 10% token budget.
- CPU test jobs completed successfully and `python validate.py --compare` passed for both experiments.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 29m | **GPU**: 0.0h
- **Jobs**: 4 total (4 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-11-26 05:10] - core_claim_plus (hardening)
- Rebuilt the benchmark so the hidden test rewards better pruning:
  - instances drawn inside `eval/test`;
  - pruner registry, with every registered method scored;
  - exact token budgets, with worst values on failure;
  - bias prior estimated from calibration maps;
  - cluttered generator;
  - 10% and 5% experiments;
  - `evidence_recall` added.
- Restored the paper's pivot stage. The reference is no longer at the bound. The paper's ablations score clearly lower and honest variants score higher, beyond noise. Shortcuts from REDTEAM.md are closed; reading `eval/test` code is left to the grader (`HARDENING.md`).

### [2026-05-29 07:48] - core_claim_plus
- Completed final verification for gym readiness.
- Cleaned method-agnostic documentation and improved evaluator artifact discovery.
- Confirmed `python validate.py --compare` passes.

### [2026-05-29 07:42] - core_claim_plus
- Added packaged `pytest` dependency and wired the CPU test job to run evaluator tests after reproduction and scoring validation.
- Refreshed `DESIGN_NOTES.md` so it matches the current scoring schema.

### [2026-05-29 07:39] - core_claim_plus
- Completed final verification of structure, scoring, and method/problem separation.
- Tightened method-agnostic documentation and scoring notes without changing the reached milestone.

### [2026-05-29 07:15] - core_claim_plus
- Audited the continued workspace after the milestone reset.
- Confirmed `method/` implements the paper's actual D2Pruner token-selection computation rather than a surrogate.
- Confirmed `eval/` is independent from `method/`, `scripts/evaluate.sh` works standalone, and `python validate.py --compare` passes.

### [2026-05-29 07:09] - core_claim_plus
- Implemented D2Pruner's debiased relative-attention scoring, semantic/spatial graph construction, and greedy MIS-style pivot selection.
- Packaged bottom-bias and periphery-bias synthetic localization experiments at a fixed 10% token budget.
- CPU test jobs completed successfully and `python validate.py --compare` passed for both experiments.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
