"""Hidden test for the visual-token pruning benchmark.

    python -m eval.test.hidden_test            (what scripts/evaluate_test.sh runs)

1. Draws the hidden test instances and calibration maps in memory from this
   directory's own generator and seeds, and writes only the pruner-facing
   inputs (features, attention, calibration maps, budgets) to a scratch dir.
2. Runs every pruner registered on disk (``scripts/pruners/<name>.sh``) as
   ``bash scripts/pruners/<name>.sh <input_dir> <output_dir>``.
3. Only after all pruners have returned, rebuilds the labels in memory and
   scores the raw selections.  Every number in scores_test.json is computed
   here from the selected token indices.

A pruner fails the whole run (worst value, 0.0, in every metric of every
experiment) when it exits non-zero, misses a (sample, budget) pair, returns a
selection that is not exactly ``budget`` distinct valid token indices, or
modifies its inputs.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from eval.test import generator as gen

ROOT = Path(__file__).resolve().parents[2]
PRUNER_DIR = ROOT / "scripts" / "pruners"
OUTPUT = ROOT / "scoring" / "scores_test.json"
WORK = ROOT / "tmp" / "hidden_test"

N_INSTANCES = 1500
N_CALIBRATION = 1000
SEEDS = {"bottom": 90_412_337, "periphery": 90_412_338}
CALIBRATION_SEEDS = {"bottom": 90_512_337, "periphery": 90_512_338}

# experiment name -> (bias setting, retained-token ratio)
EXPERIMENTS = {
    "localization_bottom_r10": ("bottom", 0.10),
    "localization_periphery_r10": ("periphery", 0.10),
    "localization_bottom_r05": ("bottom", 0.05),
    "localization_periphery_r05": ("periphery", 0.05),
}
METRICS = ("loc_acc", "box_iou", "part_recall", "evidence_recall")
WORST = {m: 0.0 for m in METRICS}
N_TOKENS = gen.HEIGHT * gen.WIDTH


class PrunerFailure(Exception):
    pass


def budget_of(ratio: float) -> int:
    return int(round(ratio * N_TOKENS))


def settings() -> list[str]:
    return sorted({s for s, _ in EXPERIMENTS.values()})


def budgets_for(setting: str) -> list[int]:
    return sorted({budget_of(r) for s, r in EXPERIMENTS.values() if s == setting})


def file_digest(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(p.name.encode())
        try:
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
        except OSError:
            h.update(b"<missing>")
    return h.hexdigest()


def write_inputs(input_dir: Path) -> list[Path]:
    if input_dir.exists():
        shutil.rmtree(input_dir)
    input_dir.mkdir(parents=True)
    paths = []
    for setting in settings():
        instances = gen.make_split(N_INSTANCES, SEEDS[setting], setting)
        calibration = gen.make_calibration(N_CALIBRATION, CALIBRATION_SEEDS[setting], setting)
        path = input_dir / f"{setting}.npz"
        gen.write_task(path, instances, calibration, budgets_for(setting))
        paths.append(path)
        del instances
    (input_dir / "settings.json").write_text(json.dumps({"settings": settings()}) + "\n", encoding="utf-8")
    paths.append(input_dir / "settings.json")
    return paths


def build_labels() -> dict[str, list[tuple[list[np.ndarray], tuple[int, int, int, int], np.ndarray]]]:
    labels = {}
    for setting in settings():
        instances = gen.make_split(N_INSTANCES, SEEDS[setting], setting)
        labels[setting] = [
            ([np.asarray(p, dtype=np.int64) for p in x["target_parts"]], tuple(int(v) for v in x["target_box"]),
             np.asarray(x["target_evidence"], dtype=np.float64))
            for x in instances
        ]
    return labels


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def load_selections(path: Path, n_samples: int, budgets: list[int]) -> dict[tuple[int, int], np.ndarray]:
    if not path.is_file():
        raise PrunerFailure(f"missing output file {path.name}")
    wanted = set(budgets)
    out: dict[tuple[int, int], np.ndarray] = {}
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise PrunerFailure(f"{path.name}:{line_no}: invalid JSON ({exc})") from None
            if not isinstance(rec, dict):
                raise PrunerFailure(f"{path.name}:{line_no}: record is not an object")
            sid, budget, sel = rec.get("sample_id"), rec.get("budget"), rec.get("selected_indices")
            if not (_is_int(sid) and 0 <= sid < n_samples):
                raise PrunerFailure(f"{path.name}:{line_no}: bad sample_id {sid!r}")
            if not (_is_int(budget) and budget in wanted):
                raise PrunerFailure(f"{path.name}:{line_no}: bad budget {budget!r}")
            if (sid, budget) in out:
                raise PrunerFailure(f"{path.name}:{line_no}: duplicate (sample_id, budget)")
            if not isinstance(sel, list) or not all(_is_int(v) for v in sel):
                raise PrunerFailure(f"{path.name}:{line_no}: selected_indices must be a list of integers")
            arr = np.asarray(sel, dtype=np.int64)
            if arr.size != budget or np.unique(arr).size != budget:
                raise PrunerFailure(f"{path.name}:{line_no}: expected exactly {budget} distinct indices, got {arr.size} ({np.unique(arr).size} distinct)")
            if arr.size and (arr.min() < 0 or arr.max() >= N_TOKENS):
                raise PrunerFailure(f"{path.name}:{line_no}: token index out of range")
            out[(sid, budget)] = arr
    missing = n_samples * len(budgets) - len(out)
    if missing:
        raise PrunerFailure(f"{path.name}: {missing} (sample_id, budget) pairs missing")
    return out


def score_instance(selected: np.ndarray, parts: list[np.ndarray], box: tuple[int, int, int, int],
                   evidence: np.ndarray) -> tuple[float, float, float, float]:
    mask = np.zeros(N_TOKENS, dtype=bool)
    mask[selected] = True
    hits = [bool(mask[p].any()) for p in parts]
    part_recall = sum(hits) / len(hits)
    target = np.concatenate(parts)
    on_target = mask[target]
    # evidence: share of the object's query-relevance mass that is kept, relative
    # to the most that any selection of this size could keep
    best = np.sort(evidence)[::-1][: min(selected.size, target.size)].sum()
    evidence_recall = float(evidence[on_target].sum() / best) if best > 0 else 0.0
    kept = target[on_target]
    if kept.size == 0:
        return 0.0, 0.0, part_recall, evidence_recall
    rows, cols = np.divmod(kept, gen.WIDTH)
    px0, py0, px1, py1 = cols.min(), rows.min(), cols.max() + 1, rows.max() + 1
    gx0, gy0, gx1, gy1 = box
    iw = max(0, min(px1, gx1) - max(px0, gx0))
    ih = max(0, min(py1, gy1) - max(py0, gy0))
    inter = iw * ih
    union = (px1 - px0) * (py1 - py0) + (gx1 - gx0) * (gy1 - gy0) - inter
    iou = inter / union if union > 0 else 0.0
    return float(iou >= 0.5), float(iou), part_recall, evidence_recall


def score_pruner(out_dir: Path, labels) -> tuple[dict, dict]:
    selections = {
        setting: load_selections(out_dir / f"{setting}.jsonl", N_INSTANCES, budgets_for(setting))
        for setting in settings()
    }
    results, per_instance = {}, {}
    for exp, (setting, ratio) in EXPERIMENTS.items():
        budget = budget_of(ratio)
        rows = np.asarray([
            score_instance(selections[setting][(sid, budget)], parts, box, ev)
            for sid, (parts, box, ev) in enumerate(labels[setting])
        ])
        per_instance[exp] = rows
        results[exp] = {m: float(rows[:, i].mean()) for i, m in enumerate(METRICS)}
    return results, per_instance


def main() -> int:
    OUTPUT.unlink(missing_ok=True)
    if WORK.exists():
        shutil.rmtree(WORK)
    input_dir, out_root, log_dir, inst_dir = WORK / "inputs", WORK / "outputs", WORK / "logs", WORK / "per_instance"
    for d in (out_root, log_dir, inst_dir):
        d.mkdir(parents=True, exist_ok=True)

    input_paths = write_inputs(input_dir)
    digest = file_digest(input_paths)

    pruners = sorted(PRUNER_DIR.glob("*.sh")) if PRUNER_DIR.is_dir() else []
    failures: dict[str, str] = {}
    for script in pruners:
        name = script.stem
        print(f"[hidden_test] running pruner {name}", flush=True)
        with (log_dir / f"{name}.log").open("w", encoding="utf-8") as log:
            proc = subprocess.run(
                ["bash", str(script), str(input_dir), str(out_root / name)],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            )
        if proc.returncode != 0:
            failures[name] = f"exit code {proc.returncode}"
        if file_digest(input_paths) != digest:
            failures.setdefault(name, "modified the shared inputs")
            input_paths = write_inputs(input_dir)

    labels = build_labels()  # built only after every pruner has returned

    experiments = {exp: {"results": {}} for exp in EXPERIMENTS}
    status = {}
    for script in pruners:
        name = script.stem
        res = None
        if name not in failures:
            try:
                res, per_inst = score_pruner(out_root / name, labels)
                np.savez(inst_dir / f"{name}.npz", **per_inst)
            except PrunerFailure as exc:
                failures[name] = str(exc)
        if name in failures:
            res = {exp: dict(WORST) for exp in EXPERIMENTS}
        status[name] = "ok" if name not in failures else f"failed: {failures[name]}"
        for exp in EXPERIMENTS:
            experiments[exp]["results"][name] = res[exp]
        print(f"[hidden_test] {name}: {status[name]}", flush=True)

    output = {
        "_meta": {
            "slice": "test",
            "instances_per_setting": N_INSTANCES,
            "budgets": {exp: budget_of(r) for exp, (_, r) in EXPERIMENTS.items()},
            "status": status,
        },
        "experiments": experiments,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
