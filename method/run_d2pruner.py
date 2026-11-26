"""Run D2Pruner on a task directory (pruner interface, see briefing/evaluation.md).

    python -m method.run_d2pruner <input_dir> <output_dir> [--alpha ..] [--theta-sim ..] [--pivot-ratio ..]

For every setting listed in <input_dir>/settings.json it reads <setting>.npz
and writes <output_dir>/<setting>.jsonl with one line per (sample, budget).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from method.d2pruner import D2PrunerConfig, estimate_bias_prior, select_tokens


def run(input_dir: Path, output_dir: Path, cfg: D2PrunerConfig) -> None:
    settings = json.loads((input_dir / "settings.json").read_text(encoding="utf-8"))["settings"]
    output_dir.mkdir(parents=True, exist_ok=True)
    for setting in settings:
        task = np.load(input_dir / f"{setting}.npz")
        feats = task["features"].astype(np.float32)
        att = task["attention"].astype(np.float64)
        height, width = int(task["height"]), int(task["width"])
        budgets = [int(b) for b in task["budgets"]]
        prior = estimate_bias_prior(task["calibration_attention"])
        with (output_dir / f"{setting}.jsonl").open("w", encoding="utf-8") as dst:
            for sid in range(att.shape[0]):
                for budget in budgets:
                    sel = select_tokens(feats[sid], att[sid], prior, height, width, budget, cfg)
                    dst.write(json.dumps({"sample_id": sid, "budget": budget, "selected_indices": sel.tolist()}) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_dir")
    parser.add_argument("output_dir")
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--theta-sim", type=float, default=0.8)
    parser.add_argument("--pivot-ratio", type=float, default=0.7)
    args = parser.parse_args()
    cfg = D2PrunerConfig(alpha=args.alpha, theta_sim=args.theta_sim, pivot_ratio=args.pivot_ratio)
    run(Path(args.input_dir), Path(args.output_dir), cfg)


if __name__ == "__main__":
    main()
