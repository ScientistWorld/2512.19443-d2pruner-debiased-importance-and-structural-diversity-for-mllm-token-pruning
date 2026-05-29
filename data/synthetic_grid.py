"""Synthetic token-grid localization benchmark for D2Pruner.

The paper's full benchmarks require multiple large MLLMs and referring
expression datasets. This controlled dataset preserves the phenomenon under
test: visual token pruning must retain small referred regions despite a strong
content-independent positional attention bias and redundant background tokens.
Each target consists of several compact components so structural diversity is
measured as coverage of the referred region, not just selection of one hotspot.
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


def _place_component(
    rng: np.random.Generator,
    height: int,
    width: int,
    occupied: np.ndarray,
    min_gap: int = 3,
    border_margin: int = 0,
) -> tuple[slice, slice]:
    for _ in range(200):
        comp_h = int(rng.integers(2, 5))
        comp_w = int(rng.integers(2, 5))
        top_min = min(border_margin, max(0, height - comp_h))
        left_min = min(border_margin, max(0, width - comp_w))
        top_max = max(top_min, height - comp_h - border_margin)
        left_max = max(left_min, width - comp_w - border_margin)
        top = int(rng.integers(top_min, top_max + 1))
        left = int(rng.integers(left_min, left_max + 1))
        r0 = max(0, top - min_gap)
        r1 = min(height, top + comp_h + min_gap)
        c0 = max(0, left - min_gap)
        c1 = min(width, left + comp_w + min_gap)
        if not occupied[r0:r1, c0:c1].any():
            return slice(top, top + comp_h), slice(left, left + comp_w)
    comp_h = int(rng.integers(2, 5))
    comp_w = int(rng.integers(2, 5))
    top_min = min(border_margin, max(0, height - comp_h))
    left_min = min(border_margin, max(0, width - comp_w))
    top_max = max(top_min, height - comp_h - border_margin)
    left_max = max(left_min, width - comp_w - border_margin)
    top = int(rng.integers(top_min, top_max + 1))
    left = int(rng.integers(left_min, left_max + 1))
    return slice(top, top + comp_h), slice(left, left + comp_w)


def _indices_from_mask(mask: np.ndarray, width: int) -> list[int]:
    rows, cols = np.nonzero(mask)
    return (rows * width + cols).astype(int).tolist()


def _make_sample(rng: np.random.Generator, height: int, width: int, dim: int, bias_mode: str) -> dict:
    n = height * width
    mask = np.zeros((height, width), dtype=bool)
    components: list[list[int]] = []
    border_margin = 5 if bias_mode == "periphery" else 0
    for comp_id in range(3):
        row_slice, col_slice = _place_component(rng, height, width, mask, border_margin=border_margin)
        comp_mask = np.zeros_like(mask)
        comp_mask[row_slice, col_slice] = True
        mask |= comp_mask
        components.append(_indices_from_mask(comp_mask, width))

    target = rng.normal(size=dim)
    target /= np.linalg.norm(target)
    background = rng.normal(size=(4, dim))
    background /= np.linalg.norm(background, axis=1, keepdims=True)

    features = np.empty((n, dim), dtype=np.float32)
    strength_by_index = np.zeros(n, dtype=np.float32)
    for comp, strength in zip(components, [1.0, 0.88, 0.76]):
        strength_by_index[np.asarray(comp, dtype=int)] = strength

    for idx in range(n):
        r, c = divmod(idx, width)
        if mask[r, c]:
            features[idx] = target + 0.30 * rng.normal(size=dim)
        else:
            proto = background[(r // 4 + c // 4) % len(background)]
            features[idx] = proto + 0.35 * rng.normal(size=dim)
    features /= np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-8)

    semantic = features @ target
    # Slightly favor one target component, mimicking localized attention peaks
    # inside the referred object. A diversity-aware method should still cover
    # the lower-scored components.
    semantic = semantic + 0.35 * strength_by_index
    semantic = (semantic - semantic.min()) / (semantic.max() - semantic.min() + 1e-7)
    prior = _bias_prior(height, width, bias_mode)
    # Raw attention is corrupted by position bias; relative attention can recover
    # semantic salience by dividing by the same prior.
    original_attention = prior * (0.15 + 0.85 * semantic) + 0.05 * rng.random(n)
    original_attention = np.maximum(original_attention, 1e-6)

    return {
        "height": height,
        "width": width,
        "features": features.round(5).tolist(),
        "original_attention": original_attention.round(6).tolist(),
        "bias_prior": prior.round(6).tolist(),
        "object_indices": np.flatnonzero(mask.reshape(-1)).astype(int).tolist(),
        "object_components": components,
        "bbox": [
            int(np.nonzero(mask)[1].min()),
            int(np.nonzero(mask)[0].min()),
            int(np.nonzero(mask)[1].max()),
            int(np.nonzero(mask)[0].max()),
        ],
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
    parser.add_argument("--samples", type=int, default=240)
    parser.add_argument("--height", type=int, default=24)
    parser.add_argument("--width", type=int, default=24)
    parser.add_argument("--dim", type=int, default=48)
    parser.add_argument("--seed", type=int, default=251219443)
    parser.add_argument("--bias-mode", choices=["bottom", "periphery"], default="bottom")
    args = parser.parse_args()
    generate_dataset(Path(args.output), args.samples, args.height, args.width, args.dim, args.seed, args.bias_mode)


if __name__ == "__main__":
    main()
