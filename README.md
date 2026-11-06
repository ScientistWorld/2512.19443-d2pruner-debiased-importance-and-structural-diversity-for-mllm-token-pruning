# D2Pruner: Debiased Importance and Structural Diversity for MLLM Token Pruning

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2512.19443"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2512.19443-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2512.19443](https://arxiv.org/abs/2512.19443) |
|:---|:---|
| **Domain** | Multimodal LLM inference acceleration |
| **TL;DR** | D2Pruner prunes visual tokens by correcting positional attention bias and enforcing spatial/semantic diversity, preserving localization quality at high pruning ratios. |

## Summary

The paper studies visual token pruning for multimodal large language models. It argues that raw attention scores are distorted by positional bias and that diversity-only methods ignore image-grid structure. D2Pruner computes relative attention by normalizing raw attention with a positional bias prior, then chooses tokens using a hybrid semantic/spatial graph and greedy neighbor exclusion.

## Problem

Can a multimodal inference system aggressively reduce the number of visual tokens while preserving the visual evidence needed for fine-grained localization and visual understanding?

## The paper's method

D2Pruner is a training-free visual token pruning framework for multimodal large language models. It combines debiased token importance with a structural diversity selection rule so retained tokens are both salient for the prompt and not redundant in the image grid.

## Key results of the paper

- On LLaVA-1.5-7B understanding tasks, the paper reports 99.2% retained performance with 74.2% FLOPs reduction.
- On InternVL-2.5-8B localization tasks, it reports 85.68% retained performance while keeping 10% of visual tokens.
- On LLaVA-NeXT-7B, it reports 5.09x prefill speedup and 7.63x KV-cache reduction at an 11.2% keep ratio.

## Run it

```bash
pip install sciworld
sw research 2512.19443 --mode innovate --agent claude-code
sw evaluate 2512.19443
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

