# Overview

- **Paper ID:** 2512.19443
- **Title:** D2Pruner: Debiased Importance and Structural Diversity for MLLM Token Pruning
- **Domain:** Multimodal LLM inference acceleration
- **TL;DR:** D2Pruner prunes visual tokens by correcting positional attention bias and enforcing spatial/semantic diversity, preserving localization quality at high pruning ratios.

## Short Summary

The paper studies visual token pruning for multimodal large language models. It argues that raw attention scores are distorted by positional bias and that diversity-only methods ignore image-grid structure. D2Pruner computes relative attention by normalizing raw attention with a positional bias prior, then chooses tokens using a hybrid semantic/spatial graph and greedy neighbor exclusion.

## Key Results

- On LLaVA-1.5-7B understanding tasks, the paper reports 99.2% retained performance with 74.2% FLOPs reduction.
- On InternVL-2.5-8B localization tasks, it reports 85.68% retained performance while keeping 10% of visual tokens.
- On LLaVA-NeXT-7B, it reports 5.09x prefill speedup and 7.63x KV-cache reduction at an 11.2% keep ratio.

## Reproduction Status

The packaged reproduction reaches `core_claim_plus` on synthetic token-grid localization benchmarks that preserve the paper's key pruning challenge across bottom and periphery positional-bias patterns. D2Pruner achieves full target-component coverage while retaining 10.07% of visual tokens in both settings; the strongest baseline reaches `object_token_recall=0.467` on bottom bias and `0.581` on periphery bias.

---

# Problem Definition

## Research Question

Can a multimodal inference system aggressively reduce the number of visual tokens while preserving the visual evidence needed for fine-grained localization and visual understanding?

## Why It Matters

Long visual token sequences dominate prefill compute and KV-cache memory in multimodal large language models. A useful solution should make inference cheaper without discarding small or spatially important regions.

## Success Criteria

A successful method keeps only a small fixed fraction of image tokens, retains tokens overlapping the referred object or salient region, and preserves strong localization performance. It should also report the retained-token fraction or a model-independent compute proxy so accuracy gains cannot be achieved by simply keeping more tokens.

---

# Paper's Method

## Key Contribution

D2Pruner is a training-free visual token pruning framework for multimodal large language models. It combines debiased token importance with a structural diversity selection rule so retained tokens are both salient for the prompt and not redundant in the image grid.

## Approach

The method prunes visual hidden states at a fixed transformer depth. It computes raw attention from the final text token to visual tokens, divides that vector by a precomputed positional bias prior, and uses the resulting relative attention as token importance.

It then builds a graph over image tokens. Edges come from a weighted fusion of min-max normalized cosine similarity between token features and 8-neighbor spatial adjacency on the original patch grid. The fused graph is thresholded to produce a binary adjacency matrix.

Selection is a two-stage greedy maximal-independent-set style procedure. First, a fixed fraction of the token budget is filled with high-importance pivots, excluding graph neighbors. The remaining budget is filled by repeatedly selecting the highest available relative-attention token and removing its neighbors. Defaults reported by the paper are pruning depth `K=2` for most tasks, `K=5` for LLaVA localization, `alpha=1.0` for understanding, `alpha=0.5` for localization, `theta_sim=0.8`, and `r_pivot=0.7`.

## Main Claims

The primary claim is that aggressive visual-token pruning can preserve fine-grained localization performance much better than raw-importance or diversity-only pruning. Secondary claims are that the method maintains general understanding accuracy, substantially reduces FLOPs and KV-cache size, and adds negligible pruning overhead.

---

# Evaluation

## Metrics

`hit_rate` is the fraction of samples where the retained tokens preserve enough target evidence for localization. For datasets with component annotations, this requires retaining at least a majority of target components; otherwise it falls back to any overlap with the target region. `object_token_recall` measures target-region coverage: for component annotations, it is the average fraction of target components with at least one retained token; otherwise it falls back to the fraction of target-region tokens retained. `retain_ratio` is the fraction of all visual tokens kept, and `flops_ratio_est` is the squared retained-token ratio, a model-independent proxy for self-attention prefill FLOPs.

Higher `hit_rate` and `object_token_recall` are better. Lower `retain_ratio` and `flops_ratio_est` are better when accuracy is maintained.

## Baselines and Targets

The benchmark includes simple reference pruners with the same output format as any submitted method. The reference target is the paper's 10% retained-token localization result on InternVL-2.5-8B across RefCOCO, RefCOCO+, and RefCOCOg.

This reproduction uses a controlled synthetic token-grid localization benchmark because the complete paper evaluation requires several 7B-8B MLLMs and many external benchmark suites. The replacement keeps the same measurement question: whether aggressive token pruning preserves all parts of a small referred region under a strong positional attention bias.

## Evaluation Protocol

Run `bash scripts/reproduce.sh` to generate the bottom-bias and periphery-bias benchmark data, produce baseline and method predictions, and write `scoring/scores.json`. Run `bash scripts/evaluate.sh` to rescore existing prediction files under `checkpoints/bottom/*_predictions.jsonl` using the bottom-bias split by default, or set `DATASET_PATH`, `CHECKPOINT_DIR`, and `EXPERIMENT_NAME` to evaluate a specific split.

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


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
