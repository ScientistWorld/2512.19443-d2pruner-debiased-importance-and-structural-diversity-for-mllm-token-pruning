"""Synthetic visual-token grid benchmark (public / train-side generator).

Each instance mimics what a visual-token pruner sees inside a multimodal LLM
at its pruning layer: one hidden-state vector per image patch on a 24 x 24
grid (576 tokens, the LLaVA-1.5 layout) and the attention that the final text
token of a referring prompt pays to every visual token.

What makes the task hard, in the order the paper describes it:

* The attention carries a content-independent positional bias (bottom-heavy
  or periphery-heavy, two bias families).  The bias enters the attention
  logits additively, and every instance also has its own smooth deviation
  from the model-level bias, so no fixed prior removes it exactly.
* The pruner never sees the bias itself.  It gets a set of calibration
  attention maps recorded with a generic, non-referring prompt on unrelated
  scenes; whatever positional prior it wants has to be estimated from those.
* Scenes are cluttered: irregular background regions with their own
  textures, several objects made of parts with different appearance,
  same-category distractor objects that also draw attention, and a few
  high-attention "sink" tokens with outlier features.
* The referred (target) object has 2-4 parts.  Attention concentrates on one
  part and is weaker and uneven on the others, so the token budget must be
  spread over the whole object to keep its full extent.

Labels (target parts, target box) are returned only to callers that ask for
them; the pruner-facing inputs are ``features``, ``attention`` and the
calibration maps.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HEIGHT = 24
WIDTH = 24
DIM = 64
BIAS_MODES = ("bottom", "periphery")

# Scene / attention difficulty settings.
CFG = {
    "n_regions": (5, 12),          # background regions per scene
    "n_materials": (6, 12),        # appearance palette shared by background and objects
    "cat_weight": 0.6,             # weight of the object-category direction in part appearance
    "n_objects": (5, 10),          # objects per scene (first one is the target)
    "target_parts": (2, 5),        # parts of the referred object
    "part_size": (3, 7),           # part side length (tokens)
    "weak_part": (0.2, 0.65),      # relevance of the non-dominant target parts
    "same_cat_prob": 0.6,          # chance an extra object shares the target category
    "same_cat": (0.25, 0.75),      # relevance of same-category distractors
    "other_obj": (0.05, 0.35),     # relevance of unrelated objects
    "generic_obj": (0.2, 0.7),     # object saliency under the generic prompt
    "focus_floor": 0.55,           # relevance floor inside a part, away from its focus
    "n_sinks": (2, 6),             # attention-sink tokens per scene
    "sink": (0.8, 1.3),            # sink relevance
    "beta": 5.0,                   # attention sharpness
    "noise": 0.35,                 # logit noise
    "inst_bias": 0.3,              # per-instance deviation from the model-level bias
}


# Public train-side seeds.  The hidden test draws its own instances.
TRAIN_SEEDS = {"bottom": 7_100_001, "periphery": 7_100_002}
TRAIN_CALIBRATION_SEEDS = {"bottom": 7_200_001, "periphery": 7_200_002}


# --------------------------------------------------------------------------
# model-level positional bias (the thing a calibration set is meant to expose)
# --------------------------------------------------------------------------

def bias_logit(height: int, width: int, mode: str) -> np.ndarray:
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
    bias = bias.reshape(-1)
    return np.log(bias / bias.mean())


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _interp_matrix(n: int, c: int) -> np.ndarray:
    pos = np.linspace(0.0, c - 1.0, n)
    lo = np.clip(np.floor(pos).astype(int), 0, c - 1)
    hi = np.clip(lo + 1, 0, c - 1)
    frac = pos - lo
    mat = np.zeros((n, c))
    mat[np.arange(n), lo] += 1.0 - frac
    mat[np.arange(n), hi] += frac
    return mat


def smooth_field(rng: np.random.Generator, height: int, width: int, depth: int, coarse: int) -> np.ndarray:
    """Low-frequency random field, unit variance per channel (approximately)."""
    grid = rng.normal(size=(coarse, coarse, depth))
    wy = _interp_matrix(height, coarse)
    wx = _interp_matrix(width, coarse)
    field = np.einsum("yc,cxd->yxd", wy, np.einsum("xk,ckd->cxd", wx, grid))
    field /= max(field.std(), 1e-8)
    return field


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(np.linalg.norm(v), 1e-12)


def _make_object(rng, occupied, height, width, n_parts, margin, gap=1):
    """Place an object made of adjacent rectangular parts on free cells.

    Returns a list of part masks (bool HxW) or None if placement failed.
    """
    for _ in range(80):
        ph, pw = int(rng.integers(*CFG["part_size"])), int(rng.integers(*CFG["part_size"]))
        top = int(rng.integers(margin, max(margin + 1, height - margin - ph + 1)))
        left = int(rng.integers(margin, max(margin + 1, width - margin - pw + 1)))
        parts = []
        obj = np.zeros((height, width), dtype=bool)
        rects = [(top, left, ph, pw)]
        ok = True
        for j in range(n_parts):
            if j > 0:
                # attach a new part to a random side of a random earlier part
                bt, bl, bh, bw = rects[int(rng.integers(0, len(rects)))]
                ph, pw = int(rng.integers(*CFG["part_size"])), int(rng.integers(*CFG["part_size"]))
                side = int(rng.integers(0, 4))
                if side == 0:  # above
                    top, left = bt - ph, bl + int(rng.integers(-pw + 1, bw))
                elif side == 1:  # below
                    top, left = bt + bh, bl + int(rng.integers(-pw + 1, bw))
                elif side == 2:  # left
                    top, left = bt + int(rng.integers(-ph + 1, bh)), bl - pw
                else:  # right
                    top, left = bt + int(rng.integers(-ph + 1, bh)), bl + bw
                rects.append((top, left, ph, pw))
            t0, l0 = max(top, margin), max(left, margin)
            t1, l1 = min(top + ph, height - margin), min(left + pw, width - margin)
            if t1 - t0 < 1 or l1 - l0 < 1:
                ok = False
                break
            m = np.zeros((height, width), dtype=bool)
            m[t0:t1, l0:l1] = True
            m &= ~obj
            if m.sum() < 3:
                ok = False
                break
            parts.append(m)
            obj |= m
        if not ok:
            continue
        rows, cols = np.nonzero(obj)
        r0, r1 = max(0, rows.min() - gap), min(height, rows.max() + 1 + gap)
        c0, c1 = max(0, cols.min() - gap), min(width, cols.max() + 1 + gap)
        if occupied[r0:r1, c0:c1].any():
            continue
        return parts
    return None


def _scene(rng: np.random.Generator, mode: str, referring: bool):
    """Build one scene.  Returns (features, relevance, target_parts or None)."""
    h, w, d = HEIGHT, WIDTH, DIM
    n = h * w
    yy, xx = np.mgrid[0:h, 0:w]

    # ---- background: irregular regions (weighted Voronoi) with textures
    n_reg = int(rng.integers(*CFG["n_regions"]))
    seeds = np.stack([rng.uniform(0, h, n_reg), rng.uniform(0, w, n_reg)], axis=1)
    scale = rng.uniform(0.6, 1.6, size=(n_reg, 2))
    offset = rng.uniform(0, 30, size=n_reg)
    dist = np.stack(
        [((yy - seeds[r, 0]) * scale[r, 0]) ** 2 + ((xx - seeds[r, 1]) * scale[r, 1]) ** 2 + offset[r]
         for r in range(n_reg)], axis=0)
    region = dist.argmin(axis=0)
    scene_vec = _unit(rng.normal(size=d))
    # appearance palette ("materials") shared by background regions and object
    # parts, so object parts are not outliers in feature space
    n_mat = int(rng.integers(*CFG["n_materials"]))
    palette = np.stack([_unit(0.5 * scene_vec + _unit(rng.normal(size=d))) for _ in range(n_mat)])
    protos = np.stack([_unit(palette[int(rng.integers(0, n_mat))] + 0.3 * _unit(rng.normal(size=d)))
                       for _ in range(n_reg)])
    feats = protos[region]
    feats = feats + 0.06 * smooth_field(rng, h, w, d, coarse=6) + 0.03 * rng.normal(size=(h, w, d))
    relevance = 0.12 * (smooth_field(rng, h, w, 1, coarse=5)[..., 0] * 0.5 + 0.5).clip(0, 1)

    # ---- objects
    occupied = np.zeros((h, w), dtype=bool)
    n_obj = int(rng.integers(*CFG["n_objects"]))
    target_parts = None
    target_cat = _unit(rng.normal(size=d))
    margin_target = 4 if mode == "periphery" else 0
    for o in range(n_obj):
        is_target = referring and o == 0
        n_parts = int(rng.integers(*CFG["target_parts"])) if is_target else int(rng.integers(1, 4))
        parts = _make_object(rng, occupied, h, w, n_parts, margin_target if is_target else 0)
        if parts is None:
            if is_target:
                return None
            continue
        same_cat = (not is_target) and referring and rng.random() < CFG["same_cat_prob"]
        if is_target or same_cat:
            cat = _unit(target_cat + (0.35 * _unit(rng.normal(size=d)) if same_cat else 0.0))
        else:
            cat = _unit(rng.normal(size=d))
        obj_mask = np.zeros((h, w), dtype=bool)
        if is_target:
            strengths = rng.uniform(*CFG["weak_part"], size=len(parts))
            strengths[int(rng.integers(0, len(parts)))] = 1.0
        elif same_cat:
            strengths = rng.uniform(*CFG["same_cat"], size=len(parts))
        elif referring:
            strengths = rng.uniform(*CFG["other_obj"], size=len(parts))
        else:  # generic prompt: every object is moderately salient
            strengths = rng.uniform(*CFG["generic_obj"], size=len(parts))
        for part, s in zip(parts, strengths):
            material = palette[int(rng.integers(0, n_mat))]
            app = _unit(material + CFG["cat_weight"] * cat + 0.3 * _unit(rng.normal(size=d)))
            pr, pc = np.nonzero(part)
            feats[pr, pc] = app + 0.05 * rng.normal(size=(len(pr), d))
            k = int(rng.integers(0, len(pr)))
            sigma = max(1.0, 0.5 * max(pr.max() - pr.min() + 1, pc.max() - pc.min() + 1))
            focus = np.exp(-((pr - pr[k]) ** 2 + (pc - pc[k]) ** 2) / (2 * sigma**2))
            relevance[pr, pc] = s * (CFG["focus_floor"] + (1.0 - CFG["focus_floor"]) * focus)
            obj_mask |= part
        occupied |= obj_mask
        if is_target:
            target_parts = parts

    # ---- attention sinks: background tokens with outlier features
    free = np.flatnonzero(~occupied.reshape(-1))
    n_sink = int(rng.integers(*CFG["n_sinks"]))
    sinks = rng.choice(free, size=n_sink, replace=False)
    sink_dir = _unit(np.cos(np.arange(d) * 0.37) + 0.5)  # model-level outlier direction
    flat_feats = feats.reshape(n, d)
    flat_rel = relevance.reshape(n)
    for s in sinks:
        flat_feats[s] = 3.0 * sink_dir + 0.05 * rng.normal(size=d)
        flat_rel[s] = rng.uniform(*CFG["sink"])

    flat_feats = flat_feats + 0.02 * rng.normal(size=(n, d))
    return flat_feats.astype(np.float32), flat_rel, target_parts


def _attention(rng, relevance: np.ndarray, mode: str) -> np.ndarray:
    logits = bias_logit(HEIGHT, WIDTH, mode)
    logits = logits + CFG["inst_bias"] * smooth_field(rng, HEIGHT, WIDTH, 1, coarse=4)[..., 0].reshape(-1)
    logits = logits + CFG["beta"] * relevance + CFG["noise"] * rng.normal(size=relevance.shape)
    logits = logits - logits.max()
    att = np.exp(logits)
    return (att / att.sum()).astype(np.float32)


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------

def make_instance(rng: np.random.Generator, mode: str) -> dict:
    while True:
        out = _scene(rng, mode, referring=True)
        if out is not None:
            break
    feats, rel, parts = out
    att = _attention(rng, rel, mode)
    target_idx = np.concatenate([np.flatnonzero(p.reshape(-1)) for p in parts])
    mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
    for p in parts:
        mask |= p
    rows, cols = np.nonzero(mask)
    return {
        "features": feats,
        "attention": att,
        "target_parts": [np.flatnonzero(p.reshape(-1)).astype(int).tolist() for p in parts],
        "target_box": [int(cols.min()), int(rows.min()), int(cols.max()) + 1, int(rows.max()) + 1],
        # latent query relevance of the target tokens, in the order of the
        # concatenated target_parts (how much answer evidence each token holds)
        "target_evidence": [round(float(v), 6) for v in rel[target_idx]],
    }


def make_calibration(n_maps: int, seed: int, mode: str) -> np.ndarray:
    rng = np.random.default_rng(seed)
    maps = np.empty((n_maps, HEIGHT * WIDTH), dtype=np.float32)
    for i in range(n_maps):
        _, rel, _ = _scene(rng, mode, referring=False)
        maps[i] = _attention(rng, rel, mode)
    return maps


def make_split(n_instances: int, seed: int, mode: str) -> list[dict]:
    rng = np.random.default_rng(seed)
    return [make_instance(rng, mode) for _ in range(n_instances)]


def write_task(path: Path, instances: list[dict], calibration: np.ndarray, budgets: list[int]) -> None:
    """Write the pruner-facing inputs of one setting (no labels)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        features=np.stack([x["features"] for x in instances]).astype(np.float16),
        attention=np.stack([x["attention"] for x in instances]).astype(np.float32),
        calibration_attention=calibration.astype(np.float32),
        budgets=np.asarray(budgets, dtype=np.int64),
        height=np.int64(HEIGHT),
        width=np.int64(WIDTH),
    )


def write_labels(path: Path, instances: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for i, x in enumerate(instances):
            f.write(json.dumps({"sample_id": i, "target_parts": x["target_parts"], "target_box": x["target_box"],
                                "target_evidence": x["target_evidence"]}) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Write a public (train-side) task file with labels for development.")
    parser.add_argument("--mode", choices=BIAS_MODES, default="bottom")
    parser.add_argument("--samples", type=int, default=400)
    parser.add_argument("--calibration-maps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--budget-ratio", type=float, nargs="+", default=[0.1])
    parser.add_argument("--out-dir", default="data/downloads/dev")
    args = parser.parse_args()
    seed = TRAIN_SEEDS[args.mode] if args.seed is None else args.seed
    instances = make_split(args.samples, seed, args.mode)
    cal = make_calibration(args.calibration_maps, TRAIN_CALIBRATION_SEEDS[args.mode], args.mode)
    budgets = [int(round(r * HEIGHT * WIDTH)) for r in args.budget_ratio]
    out = Path(args.out_dir)
    write_task(out / f"{args.mode}.npz", instances, cal, budgets)
    write_labels(out / f"{args.mode}_labels.jsonl", instances)


if __name__ == "__main__":
    main()
