from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def evaluate_predictions(dataset_path: Path, prediction_paths: list[Path], output_path: Path, experiment: str) -> dict:
    samples = load_jsonl(dataset_path)
    experiments = {
        experiment: {
            "results": {}
        }
    }
    for pred_path in sorted(prediction_paths):
        preds = load_jsonl(pred_path)
        by_id = {int(p["sample_id"]): p for p in preds}
        method = preds[0]["method"] if preds else pred_path.stem.replace("_predictions", "")
        hits = []
        recalls = []
        all_component_hits = []
        precisions = []
        retain_ratios = []
        duplicate_rates = []
        selected_bias_priors = []
        for i, sample in enumerate(samples):
            selected_list = [int(x) for x in by_id[i]["selected_indices"]]
            selected = set(selected_list)
            target = set(int(x) for x in sample["object_indices"])
            if sample.get("object_components"):
                component_hits = [
                    float(bool(selected & {int(x) for x in component}))
                    for component in sample["object_components"]
                ]
                # Localization succeeds only when a majority of the referred
                # region's annotated components remain available. This avoids
                # rewarding a pruner for preserving a single hotspot while
                # dropping the rest of the target.
                hits.append(float(sum(component_hits) >= (len(component_hits) + 1) // 2))
                recalls.append(sum(component_hits) / len(component_hits))
                all_component_hits.append(float(all(component_hits)))
            else:
                hits.append(float(bool(selected & target)))
                recalls.append(len(selected & target) / len(target))
                all_component_hits.append(float(target.issubset(selected)))
            retained_slots = len(selected_list)
            unique_retained = len(selected)
            precisions.append(len(selected & target) / max(1, retained_slots))
            retain_ratios.append(retained_slots / (int(sample["height"]) * int(sample["width"])))
            duplicate_rates.append(1.0 - unique_retained / max(1, retained_slots))
            bias_prior = [float(x) for x in sample["bias_prior"]]
            selected_bias_priors.append(sum(bias_prior[j] for j in selected_list) / max(1, retained_slots))
        experiments[experiment]["results"][method] = {
            "hit_rate": sum(hits) / len(hits),
            "object_token_recall": sum(recalls) / len(recalls),
            "all_component_hit_rate": sum(all_component_hits) / len(all_component_hits),
            "target_token_precision": sum(precisions) / len(precisions),
            "retain_ratio": sum(retain_ratios) / len(retain_ratios),
            "flops_ratio_est": (sum(retain_ratios) / len(retain_ratios)) ** 2,
            "duplicate_selection_rate": sum(duplicate_rates) / len(duplicate_rates),
            "selected_bias_prior": sum(selected_bias_priors) / len(selected_bias_priors),
        }
    output = {"experiments": experiments}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/grid_localization.jsonl")
    parser.add_argument("--predictions", nargs="+", required=True)
    parser.add_argument("--output", default="scoring/scores.json")
    parser.add_argument("--experiment", default="localization_retain10")
    args = parser.parse_args()
    result = evaluate_predictions(Path(args.dataset), [Path(p) for p in args.predictions], Path(args.output), args.experiment)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
