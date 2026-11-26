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
