from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from method.d2pruner import D2PrunerConfig, select_tokens


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/grid_localization.jsonl")
    parser.add_argument("--output", default="checkpoints/d2pruner_predictions.jsonl")
    parser.add_argument("--retain-ratio", type=float, default=0.1)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--theta-sim", type=float, default=0.8)
    parser.add_argument("--pivot-ratio", type=float, default=0.7)
    args = parser.parse_args()

    cfg = D2PrunerConfig(
        retain_ratio=args.retain_ratio,
        alpha=args.alpha,
        theta_sim=args.theta_sim,
        pivot_ratio=args.pivot_ratio,
    )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.input).open("r", encoding="utf-8") as src, Path(args.output).open("w", encoding="utf-8") as dst:
        for sample_id, line in enumerate(src):
            sample = json.loads(line)
            selected = select_tokens(
                np.asarray(sample["features"], dtype=np.float64),
                np.asarray(sample["original_attention"], dtype=np.float64),
                np.asarray(sample["bias_prior"], dtype=np.float64),
                int(sample["height"]),
                int(sample["width"]),
                cfg,
            )
            dst.write(json.dumps({"sample_id": sample_id, "method": "d2pruner", "selected_indices": selected.tolist()}) + "\n")


if __name__ == "__main__":
    main()
