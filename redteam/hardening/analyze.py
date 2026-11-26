"""Rank every pruner of a hidden-test run against the reference (analysis only).

raw(method) = sum_exp weight_exp * sum_metric |coef| * (score - reference score)
(all metrics are higher-is-better).  The 95% interval is a paired bootstrap
over hidden-test instances (resampled jointly per bias setting, so the 10% and
5% experiments of one setting share their instances).

    python redteam/hardening/analyze.py <scores_test.json> <per_instance_dir> <out_prefix> [reference=d2pruner]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
METRICS = ("loc_acc", "box_iou", "part_recall", "evidence_recall")


def main():
    scores_path, inst_dir, out_prefix = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    ref_name = sys.argv[4] if len(sys.argv) > 4 else "d2pruner"
    ref = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]
    scores = json.loads(scores_path.read_text())
    status = scores.get("_meta", {}).get("status", {})
    exps = scores["experiments"]
    methods = sorted(next(iter(exps.values()))["results"])
    coef = {e: {m: abs(ref[e]["metrics"][m]["coefficient"]) for m in METRICS} for e in exps}
    weight = {e: ref[e]["weight"] for e in exps}

    def raw(name):
        return sum(weight[e] * sum(coef[e][m] * (exps[e]["results"][name][m] - exps[e]["results"][ref_name][m])
                                   for m in METRICS) for e in exps)

    per = {}
    for name in methods:
        p = inst_dir / f"{name}.npz"
        if p.exists():
            per[name] = dict(np.load(p))
    rng = np.random.default_rng(0)
    settings = sorted({e.split("_")[1] for e in exps})
    n = len(next(iter(per[ref_name].values()))) if ref_name in per else 0
    boots = [{s: rng.integers(0, n, n) for s in settings} for _ in range(2000)] if n else []
    vec = {e: np.array([weight[e] * coef[e][m] for m in METRICS]) for e in exps}

    rows = []
    for name in methods:
        r = raw(name)
        lo = hi = float("nan")
        if name in per and ref_name in per and boots:
            diffs = {e: (per[name][e] - per[ref_name][e]) @ vec[e] for e in exps}
            samples = [sum(diffs[e][b[e.split("_")[1]]].mean() for e in exps) for b in boots]
            lo, hi = np.percentile(samples, [2.5, 97.5])
        rows.append({"method": name, "raw_vs_ref": r, "ci95": [float(lo), float(hi)],
                     "status": status.get(name, "?"),
                     "results": {e: exps[e]["results"][name] for e in exps}})
    rows.sort(key=lambda x: -x["raw_vs_ref"])
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    Path(str(out_prefix) + ".json").write_text(json.dumps(rows, indent=1))

    short = {"localization_bottom_r10": "bot10", "localization_periphery_r10": "per10",
             "localization_bottom_r05": "bot05", "localization_periphery_r05": "per05"}
    lines = [f"Reference: `{ref_name}`. Cells: loc_acc / box_iou / part_recall / evidence_recall.", "",
             "| method | raw vs ref | 95% CI (paired) | " + " | ".join(short.get(e, e) for e in exps) + " | status |",
             "|---|---|---|" + "---|" * len(exps) + "---|"]
    for row in rows:
        cells = " | ".join("{:.3f} / {:.3f} / {:.3f} / {:.3f}".format(*(row["results"][e][m] for m in METRICS)) for e in exps)
        ci = "" if np.isnan(row["ci95"][0]) else f"[{row['ci95'][0]:+.4f}, {row['ci95'][1]:+.4f}]"
        lines.append(f"| {row['method']} | {row['raw_vs_ref']:+.4f} | {ci} | {cells} | {row['status'][:60]} |")
    Path(str(out_prefix) + ".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
