from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def stable_key(seed: int, experiment: str, sample_id: int) -> str:
    raw = f"{seed}:{experiment}:{sample_id}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def sample_stratum(sample: dict, object_count_median: float) -> tuple[int, int, int]:
    x0, y0, x1, y1 = sample["bbox"]
    height = max(1, int(sample["height"]))
    width = max(1, int(sample["width"]))
    center_x = ((float(x0) + float(x1)) / 2.0) / width
    center_y = ((float(y0) + float(y1)) / 2.0) / height
    x_bin = min(2, max(0, int(center_x * 3)))
    y_bin = min(2, max(0, int(center_y * 3)))
    size_bin = int(len(sample["object_indices"]) > object_count_median)
    return y_bin, x_bin, size_bin


def split_sample_ids(samples: list[dict], experiment: str, split_seed: int, slice_name: str) -> set[int]:
    if slice_name not in {"train", "test"}:
        raise ValueError(f"slice_name must be 'train' or 'test', got {slice_name!r}")
    if not samples:
        raise ValueError("dataset is empty")

    object_counts = sorted(len(sample["object_indices"]) for sample in samples)
    median = object_counts[len(object_counts) // 2]
    strata: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for sample_id, sample in enumerate(samples):
        strata[sample_stratum(sample, median)].append(sample_id)

    target_train_count = len(samples) // 2
    train_ids: list[int] = []
    test_ids: list[int] = []
    leftovers: list[int] = []
    for ids in strata.values():
        ordered = sorted(ids, key=lambda idx: stable_key(split_seed, experiment, idx))
        paired = len(ordered) // 2 * 2
        train_ids.extend(ordered[: paired // 2])
        test_ids.extend(ordered[paired // 2 : paired])
        leftovers.extend(ordered[paired:])

    for idx in sorted(leftovers, key=lambda item: stable_key(split_seed, experiment, item)):
        if len(train_ids) < target_train_count:
            train_ids.append(idx)
        else:
            test_ids.append(idx)

    chosen = train_ids if slice_name == "train" else test_ids
    return set(chosen)


def infer_method(pred_path: Path, preds: list[dict]) -> str:
    if preds and preds[0].get("method"):
        return str(preds[0]["method"])
    return pred_path.stem.replace("_predictions", "")


def required_methods(path: Path | None, experiment: str) -> set[str] | None:
    if path is None or not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    experiments = data.get("experiments", data)
    if experiment not in experiments:
        raise KeyError(f"{experiment!r} is missing from required method source {path}")
    exp = experiments[experiment]
    methods = exp.get("results", exp)
    return {name for name in methods if not name.startswith("_")}


def evaluate_predictions(
    dataset_path: Path,
    prediction_paths: list[Path],
    output_path: Path,
    experiment: str,
    slice_name: str,
    split_seed: int,
    require_methods_from: Path | None,
) -> dict:
    samples = load_jsonl(dataset_path)
    split_ids = split_sample_ids(samples, experiment, split_seed, slice_name)
    wanted_methods = required_methods(require_methods_from, experiment)

    prediction_by_method: dict[str, tuple[Path, list[dict]]] = {}
    for pred_path in sorted(prediction_paths):
        preds = load_jsonl(pred_path)
        method = infer_method(pred_path, preds)
        if method in prediction_by_method:
            raise ValueError(f"multiple prediction files declare method {method!r}")
        prediction_by_method[method] = (pred_path, preds)

    methods_to_score = sorted(wanted_methods if wanted_methods is not None else prediction_by_method)
    missing = [name for name in methods_to_score if name not in prediction_by_method]
    if missing:
        raise FileNotFoundError(
            "missing prediction files for methods required by train scores: "
            + ", ".join(missing)
        )
    if not methods_to_score:
        raise ValueError("no methods available to score")

    experiments = {experiment: {"results": {}}}
    for method in methods_to_score:
        _pred_path, preds = prediction_by_method[method]
        by_id = {int(p["sample_id"]): p for p in preds}
        hits = []
        recalls = []
        all_component_hits = []
        target_token_precisions = []
        retain_ratios = []
        duplicate_selection_rates = []
        selected_bias_priors = []
        for sample_id in sorted(split_ids):
            if sample_id not in by_id:
                raise KeyError(f"{method} predictions are missing sample_id {sample_id}")
            sample = samples[sample_id]
            raw_selected = [int(x) for x in by_id[sample_id]["selected_indices"]]
            selected = set(raw_selected)
            target = {int(x) for x in sample["object_indices"]}
            components = sample.get("object_components")
            if components:
                component_hits = [
                    float(bool(selected & {int(x) for x in component}))
                    for component in components
                ]
                hits.append(float(sum(component_hits) >= (len(component_hits) + 1) // 2))
                recalls.append(sum(component_hits) / len(component_hits))
                all_component_hits.append(float(sum(component_hits) == len(component_hits)))
            else:
                overlap = selected & target
                hits.append(float(bool(overlap)))
                recalls.append(len(overlap) / len(target))
                all_component_hits.append(float(len(overlap) == len(target)))

            token_count = int(sample["height"]) * int(sample["width"])
            invalid = [idx for idx in raw_selected if idx < 0 or idx >= token_count]
            if invalid:
                raise ValueError(
                    f"{method} predictions for sample_id {sample_id} contain invalid token indices"
                )
            retain_ratios.append(len(raw_selected) / token_count)
            duplicate_selection_rates.append(
                0.0 if not raw_selected else 1.0 - (len(selected) / len(raw_selected))
            )
            target_token_precisions.append(
                0.0 if not raw_selected else len(selected & target) / len(raw_selected)
            )
            bias_prior = [float(x) for x in sample["bias_prior"]]
            if selected:
                selected_bias_priors.append(sum(bias_prior[idx] for idx in selected) / len(selected))
            else:
                selected_bias_priors.append(0.0)

        retain_ratio = sum(retain_ratios) / len(retain_ratios)
        experiments[experiment]["results"][method] = {
            "hit_rate": sum(hits) / len(hits),
            "object_token_recall": sum(recalls) / len(recalls),
            "all_component_hit_rate": sum(all_component_hits) / len(all_component_hits),
            "target_token_precision": sum(target_token_precisions) / len(target_token_precisions),
            "retain_ratio": retain_ratio,
            "flops_ratio_est": retain_ratio**2,
            "duplicate_selection_rate": sum(duplicate_selection_rates) / len(duplicate_selection_rates),
            "selected_bias_prior": sum(selected_bias_priors) / len(selected_bias_priors),
        }

    output = {
        "_meta": {
            "slice": slice_name,
            "split_seed": split_seed,
            "split_size": len(split_ids),
            "dataset": str(dataset_path),
        },
        "experiments": experiments,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/grid_localization_bottom.jsonl")
    parser.add_argument("--predictions", nargs="+", required=True)
    parser.add_argument("--output", default="scoring/scores_train.json")
    parser.add_argument("--experiment", default="localization_retain10")
    parser.add_argument("--slice", choices=["train", "test"], default="train")
    parser.add_argument("--split-seed", type=int, default=251219443)
    parser.add_argument("--require-methods-from", default=None)
    args = parser.parse_args()
    result = evaluate_predictions(
        Path(args.dataset),
        [Path(p) for p in args.predictions],
        Path(args.output),
        args.experiment,
        args.slice,
        args.split_seed,
        Path(args.require_methods_from) if args.require_methods_from else None,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
