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

The packaged reproduction reaches `core_claim` on a synthetic token-grid localization benchmark that preserves the paper's key pruning challenge. D2Pruner achieves full target-component coverage while retaining 10.07% of visual tokens, compared with 46.7% and 46.1% coverage for the raw-attention and diversity-only baselines at the same token budget.
