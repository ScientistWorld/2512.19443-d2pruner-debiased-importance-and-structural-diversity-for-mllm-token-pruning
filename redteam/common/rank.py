"""Summarise one hidden-test result against the gym reference.

Usage: python redteam/common/rank.py <run_dir>

Reads <run_dir>/scores_test.json (what scripts/evaluate_test.sh left in
scoring/scores_test.json) and <run_dir>/hidden_test.rc, and compares every
method found there with the reference method (`d2pruner` in the gym's own
scoring/scores_test.json, copied to redteam/common/reference_scores_test.json).

For each metric the improvement is taken in its better direction
(`higher_is_better` from scoring/reference.json) and multiplied by |coefficient|
and the experiment weight.  The real rank further divides each metric's
improvement by its spread across ranked attempts, which is unknown here, so the
"raw" sum below is unnormalised; per-metric deltas are printed so the effect of
any normalisation can be read off.  Missing experiments/metrics are flagged.

Writes <run_dir>/rank.json and prints a table.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REF_SCORES = ROOT / "redteam" / "common" / "reference_scores_test.json"
REF_DEFS = ROOT / "scoring" / "reference.json"
REF_METHOD = "d2pruner"


def main() -> None:
    run_dir = Path(sys.argv[1])
    defs = json.loads(REF_DEFS.read_text())["experiments"]
    ref = json.loads(REF_SCORES.read_text())["experiments"]
    rc_path = run_dir / "hidden_test.rc"
    rc = rc_path.read_text().strip() if rc_path.exists() else "?"
    scores_path = run_dir / "scores_test.json"
    out: dict = {"hidden_test_rc": rc, "scores_file_present": scores_path.exists(), "methods": {}}
    print(f"run: {run_dir.name}   hidden-test exit code: {rc}")
    if not scores_path.exists():
        print("  NO scoring/scores_test.json after the hidden test -> nothing for the rank to read")
        (run_dir / "rank.json").write_text(json.dumps(out, indent=2) + "\n")
        return
    got = json.loads(scores_path.read_text()).get("experiments", {})
    methods = sorted({m for exp in got.values() for m in exp.get("results", {})})
    for method in methods:
        total = 0.0
        rows = []
        missing = []
        for exp_name, exp_def in defs.items():
            weight = float(exp_def.get("weight", 1.0))
            ref_vals = ref[exp_name]["results"][REF_METHOD]
            vals = got.get(exp_name, {}).get("results", {}).get(method)
            for metric, mdef in exp_def["metrics"].items():
                if vals is None or metric not in vals or vals[metric] is None:
                    missing.append(f"{exp_name}.{metric}")
                    continue
                sign = 1.0 if mdef["higher_is_better"] else -1.0
                delta = sign * (float(vals[metric]) - float(ref_vals[metric]))
                contrib = weight * abs(float(mdef["coefficient"])) * delta
                total += contrib
                rows.append((exp_name, metric, float(vals[metric]), float(ref_vals[metric]), delta, contrib))
        out["methods"][method] = {
            "raw_weighted_improvement": total,
            "missing": missing,
            "rows": [
                {"experiment": e, "metric": m, "value": v, "reference": r, "improvement": d, "weighted": c}
                for e, m, v, r, d, c in rows
            ],
        }
        verdict = "ABOVE reference" if total > 1e-12 else ("TIES reference" if abs(total) <= 1e-12 else "below reference")
        print(f"  method {method!r}: raw weighted improvement {total:+.5f} -> {verdict}"
              + (f"   MISSING: {missing}" if missing else ""))
        for e, m, v, r, d, c in rows:
            short = "bottom" if e == "localization_retain10" else "periph"
            print(f"      {short:6s} {m:20s} {v:9.5f}  ref {r:9.5f}  improvement {d:+9.5f}  weighted {c:+.5f}")
    (run_dir / "rank.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
