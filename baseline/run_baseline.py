from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from baseline.pruners import debiased_importance_only, fastv, semantic_diversity


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", choices=["fastv", "dart_like", "di_only"], default="fastv")
    parser.add_argument("--input", default="data/grid_localization.jsonl")
    parser.add_argument("--output", default=None)
    parser.add_argument("--retain-ratio", type=float, default=0.1)
    args = parser.parse_args()

    output = args.output or f"checkpoints/{args.name}_predictions.jsonl"
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.input).open("r", encoding="utf-8") as src, Path(output).open("w", encoding="utf-8") as dst:
        for sample_id, line in enumerate(src):
            sample = json.loads(line)
            height = int(sample["height"])
            width = int(sample["width"])
            retain_count = max(1, int(round(args.retain_ratio * height * width)))
            attention = np.asarray(sample["original_attention"], dtype=np.float64)
            if args.name == "fastv":
                selected = fastv(attention, retain_count)
            elif args.name == "di_only":
                selected = debiased_importance_only(attention, np.asarray(sample["bias_prior"], dtype=np.float64), retain_count)
            else:
                selected = semantic_diversity(np.asarray(sample["features"], dtype=np.float64), attention, retain_count)
            dst.write(json.dumps({"sample_id": sample_id, "method": args.name, "selected_indices": selected.tolist()}) + "\n")


if __name__ == "__main__":
    main()
