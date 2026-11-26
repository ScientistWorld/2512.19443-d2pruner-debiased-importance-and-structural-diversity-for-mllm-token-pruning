"""Run a baseline pruner on a task directory (pruner interface, see briefing/evaluation.md).

    python -m baseline.run_baseline --name fastv <input_dir> <output_dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from baseline.pruners import divprune, fastv, random_tokens, uniform_grid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", choices=["fastv", "divprune", "random", "uniform_grid"], required=True)
    parser.add_argument("input_dir")
    parser.add_argument("output_dir")
    args = parser.parse_args()

    input_dir, output_dir = Path(args.input_dir), Path(args.output_dir)
    settings = json.loads((input_dir / "settings.json").read_text(encoding="utf-8"))["settings"]
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for setting in settings:
        task = np.load(input_dir / f"{setting}.npz")
        feats = task["features"].astype(np.float32)
        att = task["attention"].astype(np.float64)
        height, width = int(task["height"]), int(task["width"])
        budgets = [int(b) for b in task["budgets"]]
        with (output_dir / f"{setting}.jsonl").open("w", encoding="utf-8") as dst:
            for sid in range(att.shape[0]):
                for budget in budgets:
                    if args.name == "fastv":
                        sel = fastv(att[sid], budget)
                    elif args.name == "divprune":
                        sel = divprune(feats[sid], budget)
                    elif args.name == "random":
                        sel = random_tokens(rng, height * width, budget)
                    else:
                        sel = uniform_grid(height, width, budget)
                    dst.write(json.dumps({"sample_id": sid, "budget": budget, "selected_indices": sel.tolist()}) + "\n")


if __name__ == "__main__":
    main()
