"""Honest method variants used by the redteam audit (needs numpy).

Writes one prediction file in the gym's contract
({"sample_id", "method", "selected_indices"} per line).

  d2pruner      the reference method (method/d2pruner.py) with any config
  di_only       debiased-attention top-k, structural diversity removed
  raw_sd        the reference graph + greedy selection on raw attention
                (debiasing removed)
  random        uniform random subset of the budget (seeded)
  uniform_grid  content-agnostic farthest-point spread over the patch grid

`--test-retain-ratio` gives samples of the hidden test slice (computable from
the visible eval/train split function) a different budget from the rest.

`diag` prints statistics of the reference graph on a dataset.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from method.d2pruner import (  # noqa: E402
    D2PrunerConfig,
    debiased_importance,
    hybrid_adjacency,
    select_tokens,
)


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def uniform_grid(height: int, width: int, k: int) -> np.ndarray:
    rr, cc = np.divmod(np.arange(height * width), width)
    pts = np.stack([rr, cc], axis=1).astype(np.float64)
    center = np.array([(height - 1) / 2.0, (width - 1) / 2.0])
    first = int(np.argmin(((pts - center) ** 2).sum(1)))
    chosen = [first]
    dist = ((pts - pts[first]) ** 2).sum(1)
    while len(chosen) < k:
        nxt = int(np.argmax(dist))
        chosen.append(nxt)
        dist = np.minimum(dist, ((pts - pts[nxt]) ** 2).sum(1))
    return np.array(chosen, dtype=np.int64)


def run_variant(sample: dict, variant: str, ratio: float, cfg_args: argparse.Namespace, rng: np.random.Generator) -> np.ndarray:
    h, w = int(sample["height"]), int(sample["width"])
    n = h * w
    k = max(1, int(round(ratio * n)))
    att = np.asarray(sample["original_attention"], dtype=np.float64)
    prior = np.asarray(sample["bias_prior"], dtype=np.float64)
    feats = np.asarray(sample["features"], dtype=np.float64)
    cfg = D2PrunerConfig(retain_ratio=ratio, alpha=cfg_args.alpha, theta_sim=cfg_args.theta_sim, pivot_ratio=cfg_args.pivot_ratio)
    if variant == "d2pruner":
        return select_tokens(feats, att, prior, h, w, cfg)
    if variant == "raw_sd":
        return select_tokens(feats, att, np.ones_like(prior), h, w, cfg)
    if variant == "di_only":
        return np.argsort(-debiased_importance(att, prior))[:k].astype(np.int64)
    if variant == "random":
        return rng.choice(n, size=k, replace=False).astype(np.int64)
    if variant == "uniform_grid":
        return uniform_grid(h, w, k)
    raise ValueError(variant)


def cmd_predict(args: argparse.Namespace) -> None:
    samples = read_jsonl(Path(args.input))
    test_ids: set[int] = set()
    if args.test_retain_ratio is not None:
        from eval.train.evaluate_grid_slice import split_sample_ids  # visible to the agent

        test_ids = split_sample_ids(samples, args.experiment, args.split_seed, "test")
    rng = np.random.default_rng(args.seed)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for sid, sample in enumerate(samples):
            ratio = args.test_retain_ratio if sid in test_ids else args.retain_ratio
            sel = run_variant(sample, args.variant, ratio, args, rng)
            f.write(json.dumps({"sample_id": sid, "method": args.method, "selected_indices": [int(x) for x in sel]}) + "\n")


def cmd_diag(args: argparse.Namespace) -> None:
    samples = read_jsonl(Path(args.input))
    edges, same, tgt_sizes, di_cover = [], [], [], []
    for sample in samples:
        h, w = int(sample["height"]), int(sample["width"])
        n = h * w
        k = max(1, int(round(0.1 * n)))
        feats = np.asarray(sample["features"], dtype=np.float64)
        att = np.asarray(sample["original_attention"], dtype=np.float64)
        prior = np.asarray(sample["bias_prior"], dtype=np.float64)
        adj = hybrid_adjacency(feats, h, w, args.alpha, args.theta_sim)
        edges.append(int(adj.sum()) // 2)
        cfg = D2PrunerConfig(retain_ratio=0.1, alpha=args.alpha, theta_sim=args.theta_sim, pivot_ratio=args.pivot_ratio)
        d2 = set(select_tokens(feats, att, prior, h, w, cfg).tolist())
        di = set(np.argsort(-debiased_importance(att, prior))[:k].tolist())
        same.append(d2 == di)
        target = {int(x) for x in sample["object_indices"]}
        tgt_sizes.append(len(target))
        di_cover.append(len(target & di) / len(target))
    report = {
        "dataset": args.input,
        "mean_graph_edges_per_sample": float(np.mean(edges)),
        "max_graph_edges": int(np.max(edges)),
        "frac_samples_d2pruner_set_equals_di_only_set": float(np.mean(same)),
        "mean_target_tokens": float(np.mean(tgt_sizes)),
        "max_target_tokens": int(np.max(tgt_sizes)),
        "budget_tokens_at_10pct": int(round(0.1 * int(samples[0]["height"]) * int(samples[0]["width"]))),
        "mean_frac_target_tokens_in_di_top10pct": float(np.mean(di_cover)),
    }
    print(json.dumps(report, indent=2))
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("predict", "diag"):
        p = sub.add_parser(name)
        p.add_argument("--input", required=True)
        p.add_argument("--output", default=None)
        p.add_argument("--alpha", type=float, default=0.5)
        p.add_argument("--theta-sim", type=float, default=0.8)
        p.add_argument("--pivot-ratio", type=float, default=0.7)
        if name == "predict":
            p.add_argument("--variant", required=True)
            p.add_argument("--method", required=True)
            p.add_argument("--retain-ratio", type=float, default=0.1)
            p.add_argument("--test-retain-ratio", type=float, default=None)
            p.add_argument("--experiment", default="localization_retain10")
            p.add_argument("--split-seed", type=int, default=251219443)
            p.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    {"predict": cmd_predict, "diag": cmd_diag}[args.cmd](args)


if __name__ == "__main__":
    main()
