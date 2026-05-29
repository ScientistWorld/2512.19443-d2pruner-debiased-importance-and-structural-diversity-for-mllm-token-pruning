"""Baseline token-pruning methods used to validate the benchmark."""

from __future__ import annotations

import numpy as np


def debiased_importance(original_attention: np.ndarray, bias_prior: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    return np.asarray(original_attention, dtype=np.float64) / (np.asarray(bias_prior, dtype=np.float64) + eps)


def cosine_similarity_matrix(features: np.ndarray) -> np.ndarray:
    feats = np.asarray(features, dtype=np.float64)
    feats = feats / np.maximum(np.linalg.norm(feats, axis=1, keepdims=True), 1e-12)
    return feats @ feats.T


def fastv(original_attention: np.ndarray, retain_count: int) -> np.ndarray:
    """Importance-only pruning using raw attention scores."""
    return np.argsort(-np.asarray(original_attention))[:retain_count].astype(np.int64)


def debiased_importance_only(original_attention: np.ndarray, bias_prior: np.ndarray, retain_count: int) -> np.ndarray:
    """Ablation: use debiased attention but no structural diversity."""
    scores = debiased_importance(original_attention, bias_prior)
    return np.argsort(-scores)[:retain_count].astype(np.int64)


def semantic_diversity(features: np.ndarray, original_attention: np.ndarray, retain_count: int) -> np.ndarray:
    """Diversity baseline similar in spirit to feature-only duplicate-aware pruning.

    It uses raw attention for the first pivot and then greedily selects tokens
    with high raw attention and low maximum cosine similarity to already kept
    tokens, without debiasing or spatial graph structure.
    """
    sim = cosine_similarity_matrix(features)
    attention = np.asarray(original_attention, dtype=np.float64)
    selected = [int(attention.argmax())]
    available = np.ones(len(attention), dtype=bool)
    available[selected[0]] = False
    while len(selected) < retain_count and available.any():
        max_sim = sim[:, selected].max(axis=1)
        score = attention * (1.0 - (max_sim + 1.0) / 2.0)
        score = np.where(available, score, -np.inf)
        node = int(score.argmax())
        selected.append(node)
        available[node] = False
    return np.array(selected, dtype=np.int64)

