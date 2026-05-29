# Paper's Method

## Key Contribution

D2Pruner is a training-free visual token pruning framework for multimodal large language models. It combines debiased token importance with a structural diversity selection rule so retained tokens are both salient for the prompt and not redundant in the image grid.

## Approach

The method prunes visual hidden states at a fixed transformer depth. It computes raw attention from the final text token to visual tokens, divides that vector by a precomputed positional bias prior, and uses the resulting relative attention as token importance.

It then builds a graph over image tokens. Edges come from a weighted fusion of min-max normalized cosine similarity between token features and 8-neighbor spatial adjacency on the original patch grid. The fused graph is thresholded to produce a binary adjacency matrix.

Selection is a two-stage greedy maximal-independent-set style procedure. First, a fixed fraction of the token budget is filled with high-importance pivots, excluding graph neighbors. The remaining budget is filled by repeatedly selecting the highest available relative-attention token and removing its neighbors. Defaults reported by the paper are pruning depth `K=2` for most tasks, `K=5` for LLaVA localization, `alpha=1.0` for understanding, `alpha=0.5` for localization, `theta_sim=0.8`, and `r_pivot=0.7`.

## Main Claims

The primary claim is that aggressive visual-token pruning can preserve fine-grained localization performance much better than raw-importance or diversity-only pruning. Secondary claims are that the method maintains general understanding accuracy, substantially reduces FLOPs and KV-cache size, and adds negligible pruning overhead.
