"""Baseline visual-token pruners (same interface as any submitted method)."""

from __future__ import annotations

import numpy as np


def fastv(attention: np.ndarray, budget: int) -> np.ndarray:
    """FastV-style importance pruning: keep the tokens with the highest raw attention."""
    return np.argsort(-np.asarray(attention, dtype=np.float64), kind="stable")[:budget].astype(np.int64)


def divprune(features: np.ndarray, budget: int) -> np.ndarray:
    """DivPrune-style diversity pruning (greedy max-min diversity in cosine distance).

    The first token is the one whose nearest neighbour is farthest away; each
    further token maximises its minimum cosine distance to the kept set.  No
    attention or position is used.
    """
    feats = np.asarray(features, dtype=np.float64)
    feats = feats / np.maximum(np.linalg.norm(feats, axis=1, keepdims=True), 1e-12)
    dist = 1.0 - feats @ feats.T
    n = dist.shape[0]
    np.fill_diagonal(dist, np.inf)
    first = int(np.argmax(dist.min(axis=1)))
    np.fill_diagonal(dist, 0.0)
    selected = [first]
    chosen = np.zeros(n, dtype=bool)
    chosen[first] = True
    min_dist = dist[first].copy()
    while len(selected) < budget:
        cand = np.where(chosen, -np.inf, min_dist)
        node = int(np.argmax(cand))
        selected.append(node)
        chosen[node] = True
        min_dist = np.minimum(min_dist, dist[node])
    return np.asarray(selected, dtype=np.int64)


def random_tokens(rng: np.random.Generator, n_tokens: int, budget: int) -> np.ndarray:
    return np.sort(rng.choice(n_tokens, size=budget, replace=False)).astype(np.int64)


def uniform_grid(height: int, width: int, budget: int) -> np.ndarray:
    """Content-agnostic, evenly spread tokens (exactly ``budget`` of them)."""
    pos = (np.arange(budget) + 0.5) * (height * width) / budget
    # stagger rows so that the lattice is spread in both directions
    idx = np.unique(np.floor(pos).astype(np.int64))
    if len(idx) < budget:
        rest = np.setdiff1d(np.arange(height * width), idx)[: budget - len(idx)]
        idx = np.concatenate([idx, rest])
    return np.sort(idx[:budget])
