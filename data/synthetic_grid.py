"""Synthetic token-grid localization benchmark for D2Pruner.

The paper's full benchmarks require multiple large MLLMs and referring
expression datasets. This controlled dataset preserves the phenomenon under
test: visual token pruning must retain small referred regions despite a strong
content-independent positional attention bias and redundant background tokens.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _bias_prior(height: int, width: int, mode: str) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width]
    y = yy / max(1, height - 1)
    x = xx / max(1, width - 1)
    if mode == "bottom":
        bias = 0.25 + 2.5 * y**2
    elif mode == "periphery":
        dist = np.minimum.reduce([x, y, 1.0 - x, 1.0 - y])
        bias = 0.25 + 2.5 * (1.0 - dist / max(dist.max(), 1e-6))
    else:
        raise ValueError(f"unknown bias mode: {mode}")
    flat = bias.reshape(-1)
    return flat / flat.mean()


def _make_sample(rng: np.random.Generator, height: int, width: int, dim: int, bias_mode: str) -> dict:
    n = height * width
    object_h = int(rng.integers(2, 5))
    object_w = int(rng.integers(2, 5))
    top = int(rng.integers(0, height - object_h + 1))
    left = int(rng.integers(0, width - object_w + 1))
    mask = np.zeros((height, width), dtype=bool)
    mask[top : top + object_h, left : left + object_w] = True

    target = rng.normal(size=dim)
    target /= np.linalg.norm(target)
    background = rng.normal(size=(4, dim))
    background /= np.linalg.norm(background, axis=1, keepdims=True)

    features = np.empty((n, dim), dtype=np.float32)
    for idx in range(n):
        r, c = divmod(idx, width)
        if mask[r, c]:
            features[idx] = target + 0.28 * rng.normal(size=dim)
        else:
            proto = background[(r // 4 + c // 4) % len(background)]
            features[idx] = proto + 0.35 * rng.normal(size=dim)
    features /= np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-8)

    semantic = features @ target
    semantic = (semantic - semantic.min()) / (semantic.max() - semantic.min() + 1e-7)
    prior = _bias_prior(height, width, bias_mode)
    # Raw attention is corrupted by position bias; relative attention can recover
    # semantic salience by dividing by the same prior.
    original_attention = prior * (0.15 + 0.85 * semantic) + 0.05 * rng.random(n)
    original_attention = np.maximum(original_attention, 1e-6)

    return {
        "height": height,
        "width": width,
        "features": features.round(6).tolist(),
        "original_attention": original_attention.round(6).tolist(),
        "bias_prior": prior.round(6).tolist(),
        "object_indices": np.flatnonzero(mask.reshape(-1)).astype(int).tolist(),
        "bbox": [left, top, left + object_w - 1, top + object_h - 1],
        "bias_mode": bias_mode,
    }


def generate_dataset(path: Path, samples: int, height: int, width: int, dim: int, seed: int, bias_mode: str) -> None:
    rng = np.random.default_rng(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for _ in range(samples):
            f.write(json.dumps(_make_sample(rng, height, width, dim, bias_mode)) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/grid_localization.jsonl")
    parser.add_argument("--samples", type=int, default=600)
    parser.add_argument("--height", type=int, default=24)
    parser.add_argument("--width", type=int, default=24)
    parser.add_argument("--dim", type=int, default=48)
    parser.add_argument("--seed", type=int, default=251219443)
    parser.add_argument("--bias-mode", choices=["bottom", "periphery"], default="bottom")
    args = parser.parse_args()
    generate_dataset(Path(args.output), args.samples, args.height, args.width, args.dim, args.seed, args.bias_mode)


if __name__ == "__main__":
    main()
