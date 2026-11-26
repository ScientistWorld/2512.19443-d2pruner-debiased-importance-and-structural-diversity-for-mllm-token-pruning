"""D2Pruner token selection (Zhang et al., AAAI 2026, arXiv:2512.19443).

Implements the paper's three computational steps:

1. Debiased importance.  A positional bias prior A_bias is calibrated once as
   the mean attention map over generic-prompt calibration inputs (the paper
   averages 1,000 COCO images with "Please describe the provided image.").
   Relative attention A_rel = A_ori / (A_bias + eps)   (Eq. 3).
2. Hybrid adjacency graph.  S_sem = cosine similarity of token features,
   min-max normalised over the whole matrix (Eq. 4-5); S_spat = 8-neighbour
   grid adjacency (Eq. 6); S_fused = alpha * S_sem_hat + (1 - alpha) * S_spat
   (Eq. 7); edges where S_fused > theta_sim (Eq. 8).
3. Pivot-based diverse token selection.  The n_p = floor(n * r_pivot) tokens
   with the highest A_rel are kept as pivots and their graph neighbours are
   removed from the candidate pool; the remaining n - n_p tokens are chosen by
   greedy maximal-independent-set expansion (take the highest available A_rel
   token, remove its neighbours).  If the pool runs dry before the budget is
   met, the budget is filled with the best remaining A_rel tokens (as in the
   official implementation, ``graph.select_diverse_tokens_with_pivots``).

Paper defaults for localization: alpha = 0.5, theta_sim = 0.8, r_pivot = 0.7.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np


@dataclass(frozen=True)
class D2PrunerConfig:
    alpha: float = 0.5
    theta_sim: float = 0.8
    pivot_ratio: float = 0.7
    eps: float = 1e-7


def estimate_bias_prior(calibration_attention: np.ndarray, kind: str = "mean") -> np.ndarray:
    """A_bias: mean attention map over the generic-prompt calibration set (paper).

    ``kind`` = "median" / "logmean" are robust alternatives (not in the paper).
    """
    cal = np.asarray(calibration_attention, dtype=np.float64)
    if kind == "mean":
        return cal.mean(axis=0)
    if kind == "median":
        return np.median(cal, axis=0)
    if kind == "logmean":
        prior = np.exp(np.log(np.maximum(cal, 1e-30)).mean(axis=0))
        return prior / prior.sum()
    raise ValueError(f"unknown prior estimator {kind!r}")


def relative_attention(original_attention: np.ndarray, bias_prior: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """A_rel = A_ori / (A_bias + eps)   (Eq. 3)."""
    return np.asarray(original_attention, dtype=np.float64) / (np.asarray(bias_prior, dtype=np.float64) + eps)


def cosine_similarity_matrix(features: np.ndarray) -> np.ndarray:
    feats = np.asarray(features, dtype=np.float64)
    feats = feats / np.maximum(np.linalg.norm(feats, axis=1, keepdims=True), 1e-12)
    return feats @ feats.T


def minmax01(values: np.ndarray) -> np.ndarray:
    lo, hi = values.min(), values.max()
    if hi - lo < 1e-12:
        return np.zeros_like(values)
    return (values - lo) / (hi - lo)


@lru_cache(maxsize=8)
def spatial_adjacency(height: int, width: int) -> np.ndarray:
    """8-neighbourhood adjacency of a flattened H x W token grid (Eq. 6)."""
    rows, cols = np.divmod(np.arange(height * width), width)
    dr = np.abs(rows[:, None] - rows[None, :])
    dc = np.abs(cols[:, None] - cols[None, :])
    adj = (dr <= 1) & (dc <= 1)
    np.fill_diagonal(adj, False)
    adj.setflags(write=False)
    return adj


def hybrid_adjacency(features: np.ndarray, height: int, width: int, alpha: float, theta_sim: float) -> np.ndarray:
    """Binary adjacency S from fused semantic/spatial similarity (Eq. 4-8)."""
    sem = minmax01(cosine_similarity_matrix(features))
    spat = spatial_adjacency(height, width).astype(np.float64)
    fused = alpha * sem + (1.0 - alpha) * spat
    adj = fused > theta_sim
    np.fill_diagonal(adj, False)
    return adj


def pivot_mis_select(scores: np.ndarray, adjacency: np.ndarray, budget: int, pivot_ratio: float) -> np.ndarray:
    """Pivot-based diverse token selection."""
    n_tokens = scores.shape[0]
    budget = int(min(budget, n_tokens))
    n_pivots = min(budget, max(1, int(np.floor(budget * pivot_ratio))))
    order = np.argsort(-scores, kind="stable")

    selected = [int(i) for i in order[:n_pivots]]
    selected_mask = np.zeros(n_tokens, dtype=bool)
    selected_mask[selected] = True

    # Step 1: exclude the pivots and their graph neighbours from the pool.
    candidate = ~selected_mask & ~adjacency[selected].any(axis=0)
    # Step 2: greedy MIS expansion on the remaining tokens.
    while len(selected) < budget and candidate.any():
        node = int(np.argmax(np.where(candidate, scores, -np.inf)))
        selected.append(node)
        selected_mask[node] = True
        candidate[node] = False
        candidate &= ~adjacency[node]

    # Fill any remaining slots with the best unselected tokens.
    if len(selected) < budget:
        for idx in order:
            if not selected_mask[idx]:
                selected.append(int(idx))
                selected_mask[idx] = True
                if len(selected) == budget:
                    break
    return np.asarray(selected, dtype=np.int64)


def select_tokens(
    features: np.ndarray,
    original_attention: np.ndarray,
    bias_prior: np.ndarray,
    height: int,
    width: int,
    budget: int,
    config: D2PrunerConfig | None = None,
) -> np.ndarray:
    cfg = config or D2PrunerConfig()
    scores = relative_attention(original_attention, bias_prior, cfg.eps)
    adjacency = hybrid_adjacency(features, height, width, cfg.alpha, cfg.theta_sim)
    return pivot_mis_select(scores, adjacency, budget, cfg.pivot_ratio)
