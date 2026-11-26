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
