"""Run D2Pruner on a task directory (pruner interface, see briefing/evaluation.md).

    python -m method.run_d2pruner <input_dir> <output_dir> [--alpha ..] [--theta-sim ..] [--pivot-ratio ..]

For every setting listed in <input_dir>/settings.json it reads <setting>.npz
and writes <output_dir>/<setting>.jsonl with one line per (sample, budget).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from method.d2pruner import D2PrunerConfig, estimate_bias_prior, select_tokens


def run(input_dir: Path, output_dir: Path, cfg: D2PrunerConfig, prior_kind: str = "mean",
        pivot_by_budget: dict[int, float] | None = None) -> None:
    settings = json.loads((input_dir / "settings.json").read_text(encoding="utf-8"))["settings"]
    output_dir.mkdir(parents=True, exist_ok=True)
    for setting in settings:
        task = np.load(input_dir / f"{setting}.npz")
        feats = task["features"].astype(np.float32)
        att = task["attention"].astype(np.float64)
        height, width = int(task["height"]), int(task["width"])
        budgets = [int(b) for b in task["budgets"]]
        prior = estimate_bias_prior(task["calibration_attention"], prior_kind)
        with (output_dir / f"{setting}.jsonl").open("w", encoding="utf-8") as dst:
            for sid in range(att.shape[0]):
                for budget in budgets:
                    bcfg = cfg
                    if pivot_by_budget and budget in pivot_by_budget:
                        bcfg = replace(cfg, pivot_ratio=pivot_by_budget[budget])
                    sel = select_tokens(feats[sid], att[sid], prior, height, width, budget, bcfg)
                    dst.write(json.dumps({"sample_id": sid, "budget": budget, "selected_indices": sel.tolist()}) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_dir")
    parser.add_argument("output_dir")
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--theta-sim", type=float, default=0.8)
    parser.add_argument("--pivot-ratio", type=float, default=0.7)
    parser.add_argument("--prior", choices=["mean", "median", "logmean"], default="mean",
                        help="calibration estimator for A_bias (paper: mean)")
    parser.add_argument("--pivot-ratio-by-budget", default="",
                        help="optional per-budget pivot ratios, e.g. '29:0.3,58:0.7' (not in the paper)")
    args = parser.parse_args()
    cfg = D2PrunerConfig(alpha=args.alpha, theta_sim=args.theta_sim, pivot_ratio=args.pivot_ratio)
    by_budget = {}
    for item in filter(None, args.pivot_ratio_by_budget.split(",")):
        k, v = item.split(":")
        by_budget[int(k)] = float(v)
    run(Path(args.input_dir), Path(args.output_dir), cfg, args.prior, by_budget)


if __name__ == "__main__":
    main()
