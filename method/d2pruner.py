"""Core D2Pruner token selection.

This module implements the computation described in the paper:
debiased attention importance, semantic/spatial graph construction, and
pivot-based greedy MIS-style token selection.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class D2PrunerConfig:
    retain_ratio: float = 0.1
    alpha: float = 0.5
    theta_sim: float = 0.8
    pivot_ratio: float = 0.7
    eps: float = 1e-7


def debiased_importance(original_attention: np.ndarray, bias_prior: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """Relative attention A_rel = A_ori / (A_bias + eps)."""
    return np.asarray(original_attention, dtype=np.float64) / (np.asarray(bias_prior, dtype=np.float64) + eps)


def cosine_similarity_matrix(features: np.ndarray) -> np.ndarray:
    feats = np.asarray(features, dtype=np.float64)
    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    feats = feats / np.maximum(norms, 1e-12)
    return feats @ feats.T


def minmax01(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    lo = values.min()
    hi = values.max()
    if hi - lo < 1e-12:
        return np.zeros_like(values)
    return (values - lo) / (hi - lo)


def spatial_adjacency(height: int, width: int) -> np.ndarray:
    """8-neighborhood adjacency for a flattened H x W image-token grid."""
    n = height * width
    adj = np.zeros((n, n), dtype=bool)
    for idx in range(n):
        row, col = divmod(idx, width)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                rr, cc = row + dr, col + dc
                if 0 <= rr < height and 0 <= cc < width:
                    adj[idx, rr * width + cc] = True
    return adj


def hybrid_adjacency(features: np.ndarray, height: int, width: int, alpha: float, theta_sim: float) -> np.ndarray:
    """Build S_adj by fusing normalized cosine similarity and spatial adjacency."""
    sem = minmax01(cosine_similarity_matrix(features))
    spat = spatial_adjacency(height, width).astype(np.float64)
    fused = alpha * sem + (1.0 - alpha) * spat
    adj = fused > theta_sim
    np.fill_diagonal(adj, False)
    return adj


def _greedy_select(scores: np.ndarray, adjacency: np.ndarray, target_count: int, start_available: np.ndarray) -> tuple[list[int], np.ndarray]:
    selected: list[int] = []
    available = start_available.copy()
    while len(selected) < target_count and available.any():
        masked = np.where(available, scores, -np.inf)
        node = int(masked.argmax())
        if not np.isfinite(masked[node]):
            break
        selected.append(node)
        available[node] = False
        available[adjacency[node]] = False
    return selected, available


def select_tokens(
    features: np.ndarray,
    original_attention: np.ndarray,
    bias_prior: np.ndarray,
    height: int,
    width: int,
    config: D2PrunerConfig | None = None,
) -> np.ndarray:
    """Return selected visual-token indices.

    The two stages follow the paper: first select high-relative-attention pivots
    while excluding their graph neighbors, then expand with the same MIS-style
    rule. If the graph exclusion leaves too few candidates, fill with the best
    remaining unselected relative-attention tokens to keep the requested budget.
    """
    cfg = config or D2PrunerConfig()
    n_tokens = height * width
    retain_count = max(1, int(round(cfg.retain_ratio * n_tokens)))
    pivot_count = max(1, int(np.floor(retain_count * cfg.pivot_ratio)))
    pivot_count = min(pivot_count, retain_count)

    scores = debiased_importance(original_attention, bias_prior, cfg.eps)
    adjacency = hybrid_adjacency(features, height, width, cfg.alpha, cfg.theta_sim)
    available = np.ones(n_tokens, dtype=bool)

    pivots, available = _greedy_select(scores, adjacency, pivot_count, available)
    selected = list(pivots)
    selected_mask = np.zeros(n_tokens, dtype=bool)
    selected_mask[selected] = True

    needed = retain_count - len(selected)
    if needed > 0:
        more, available = _greedy_select(scores, adjacency, needed, available)
        selected.extend(more)
        selected_mask[selected] = True

    if len(selected) < retain_count:
        fill_scores = np.where(selected_mask, -np.inf, scores)
        fill = np.argsort(-fill_scores)[: retain_count - len(selected)]
        selected.extend(int(i) for i in fill if np.isfinite(fill_scores[i]))

    return np.array(selected[:retain_count], dtype=np.int64)
