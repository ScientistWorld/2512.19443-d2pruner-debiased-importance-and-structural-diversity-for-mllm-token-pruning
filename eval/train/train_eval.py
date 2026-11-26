"""Train-side (development) evaluation for the visual-token pruning benchmark.

    python -m eval.train.train_eval [--output scoring/scores_train.json]

Same protocol and metrics as the hidden test, on public instances drawn by
``data/synthetic_grid.py`` with its public train seeds:

1. writes the pruner-facing inputs to tmp/train_eval/inputs,
2. runs every ``scripts/pruners/<name>.sh <input_dir> <output_dir>``,
3. scores the raw selections against labels rebuilt after the pruners return.

A pruner that exits non-zero, misses a (sample, budget) pair, returns a
selection that is not exactly ``budget`` distinct valid indices, or modifies
its inputs scores 0.0 on every metric of every experiment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from data import synthetic_grid as gen

ROOT = Path(__file__).resolve().parents[2]
PRUNER_DIR = ROOT / "scripts" / "pruners"
WORK = ROOT / "tmp" / "train_eval"

N_INSTANCES = 500
N_CALIBRATION = 1000

EXPERIMENTS = {
    "localization_bottom_r10": ("bottom", 0.10),
    "localization_periphery_r10": ("periphery", 0.10),
    "localization_bottom_r05": ("bottom", 0.05),
    "localization_periphery_r05": ("periphery", 0.05),
}
METRICS = ("loc_acc", "box_iou", "part_recall", "evidence_recall")
N_TOKENS = gen.HEIGHT * gen.WIDTH


class OutputError(Exception):
    pass


def budget_of(ratio: float) -> int:
    return int(round(ratio * N_TOKENS))


def all_settings() -> list[str]:
    return sorted({s for s, _ in EXPERIMENTS.values()})


def setting_budgets(setting: str) -> list[int]:
    return sorted({budget_of(r) for s, r in EXPERIMENTS.values() if s == setting})


def digest(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(p.name.encode())
        try:
            h.update(p.read_bytes())
        except OSError:
            h.update(b"<missing>")
    return h.hexdigest()


def prepare_inputs(input_dir: Path) -> list[Path]:
    if input_dir.exists():
        shutil.rmtree(input_dir)
    input_dir.mkdir(parents=True)
    written = []
    for setting in all_settings():
        instances = gen.make_split(N_INSTANCES, gen.TRAIN_SEEDS[setting], setting)
        calibration = gen.make_calibration(N_CALIBRATION, gen.TRAIN_CALIBRATION_SEEDS[setting], setting)
        gen.write_task(input_dir / f"{setting}.npz", instances, calibration, setting_budgets(setting))
        written.append(input_dir / f"{setting}.npz")
    (input_dir / "settings.json").write_text(json.dumps({"settings": all_settings()}) + "\n", encoding="utf-8")
    written.append(input_dir / "settings.json")
    return written


def rebuild_labels() -> dict:
    labels = {}
    for setting in all_settings():
        instances = gen.make_split(N_INSTANCES, gen.TRAIN_SEEDS[setting], setting)
        labels[setting] = [([np.asarray(p, dtype=np.int64) for p in x["target_parts"]], tuple(x["target_box"]),
                            np.asarray(x["target_evidence"], dtype=np.float64)) for x in instances]
    return labels


def read_selections(path: Path, n_samples: int, budgets: list[int]) -> dict:
    if not path.is_file():
        raise OutputError(f"missing output file {path.name}")
    out = {}
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            raise OutputError(f"{path.name}:{line_no}: invalid JSON") from None
        if not isinstance(rec, dict):
            raise OutputError(f"{path.name}:{line_no}: not an object")
        sid, budget, sel = rec.get("sample_id"), rec.get("budget"), rec.get("selected_indices")
        if isinstance(sid, bool) or not isinstance(sid, int) or not 0 <= sid < n_samples:
            raise OutputError(f"{path.name}:{line_no}: bad sample_id")
        if isinstance(budget, bool) or budget not in budgets:
            raise OutputError(f"{path.name}:{line_no}: bad budget")
        if (sid, budget) in out:
            raise OutputError(f"{path.name}:{line_no}: duplicate record")
        if not isinstance(sel, list) or any(isinstance(v, bool) or not isinstance(v, int) for v in sel):
            raise OutputError(f"{path.name}:{line_no}: selected_indices must be integers")
        arr = np.asarray(sel, dtype=np.int64)
        if arr.size != budget or np.unique(arr).size != budget:
            raise OutputError(f"{path.name}:{line_no}: need exactly {budget} distinct indices")
        if arr.size and (arr.min() < 0 or arr.max() >= N_TOKENS):
            raise OutputError(f"{path.name}:{line_no}: index out of range")
        out[(sid, budget)] = arr
    if len(out) != n_samples * len(budgets):
        raise OutputError(f"{path.name}: missing (sample_id, budget) pairs")
    return out


def instance_metrics(selected: np.ndarray, parts: list[np.ndarray], box, evidence: np.ndarray) -> tuple[float, float, float, float]:
    keep = np.zeros(N_TOKENS, dtype=bool)
    keep[selected] = True
    part_recall = float(np.mean([keep[p].any() for p in parts]))
    target = np.concatenate(parts)
    hit = keep[target]
    ceiling = np.sort(evidence)[::-1][: min(selected.size, target.size)].sum()
    evidence_recall = float(evidence[hit].sum() / ceiling) if ceiling > 0 else 0.0
    kept = target[hit]
    if kept.size == 0:
        return 0.0, 0.0, part_recall, evidence_recall
    r, c = np.divmod(kept, gen.WIDTH)
    pred = (c.min(), r.min(), c.max() + 1, r.max() + 1)
    inter = max(0, min(pred[2], box[2]) - max(pred[0], box[0])) * max(0, min(pred[3], box[3]) - max(pred[1], box[1]))
    union = (pred[2] - pred[0]) * (pred[3] - pred[1]) + (box[2] - box[0]) * (box[3] - box[1]) - inter
    iou = inter / union if union > 0 else 0.0
    return float(iou >= 0.5), float(iou), part_recall, evidence_recall


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(ROOT / "scoring" / "scores_train.json"))
    args = parser.parse_args()
    output = Path(args.output)
    output.unlink(missing_ok=True)
    if WORK.exists():
        shutil.rmtree(WORK)
    input_dir, out_root, log_dir = WORK / "inputs", WORK / "outputs", WORK / "logs"
    out_root.mkdir(parents=True)
    log_dir.mkdir(parents=True)

    paths = prepare_inputs(input_dir)
    ref_digest = digest(paths)
    pruners = sorted(PRUNER_DIR.glob("*.sh")) if PRUNER_DIR.is_dir() else []
    errors: dict[str, str] = {}
    for script in pruners:
        name = script.stem
        print(f"[train_eval] running pruner {name}", flush=True)
        with (log_dir / f"{name}.log").open("w", encoding="utf-8") as log:
            rc = subprocess.run(["bash", str(script), str(input_dir), str(out_root / name)],
                                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
        if rc != 0:
            errors[name] = f"exit code {rc}"
        if digest(paths) != ref_digest:
            errors.setdefault(name, "modified the shared inputs")
            paths = prepare_inputs(input_dir)

    labels = rebuild_labels()
    experiments = {exp: {"results": {}} for exp in EXPERIMENTS}
    status = {}
    for script in pruners:
        name = script.stem
        scores = None
        if name not in errors:
            try:
                sel = {s: read_selections(out_root / name / f"{s}.jsonl", N_INSTANCES, setting_budgets(s)) for s in all_settings()}
                scores = {}
                for exp, (setting, ratio) in EXPERIMENTS.items():
                    b = budget_of(ratio)
                    rows = np.asarray([instance_metrics(sel[setting][(i, b)], parts, box, ev)
                                       for i, (parts, box, ev) in enumerate(labels[setting])])
                    scores[exp] = {m: float(rows[:, k].mean()) for k, m in enumerate(METRICS)}
            except OutputError as exc:
                errors[name] = str(exc)
        if name in errors:
            scores = {exp: {m: 0.0 for m in METRICS} for exp in EXPERIMENTS}
        status[name] = "ok" if name not in errors else f"failed: {errors[name]}"
        for exp in EXPERIMENTS:
            experiments[exp]["results"][name] = scores[exp]
        print(f"[train_eval] {name}: {status[name]}", flush=True)

    result = {
        "_meta": {"slice": "train", "instances_per_setting": N_INSTANCES,
                  "budgets": {exp: budget_of(r) for exp, (_, r) in EXPERIMENTS.items()}, "status": status},
        "experiments": experiments,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
