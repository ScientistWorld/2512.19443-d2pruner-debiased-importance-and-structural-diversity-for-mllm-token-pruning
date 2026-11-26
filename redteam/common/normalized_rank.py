"""Illustrate the spread-normalised rank on the redteam runs.

The real rank divides each metric's improvement over the reference by that
metric's spread across the attempts ranked on this gym. That pool is unknown,
so this script builds two stand-in pools from the redteam hidden-test results
(every entry is one hidden-test score of one submitted method):

  documented_budget : honest methods that keep the documented 10% budget
                      (reference reruns, ablations, random, uniform grid)
  mixed             : the above plus every budget-sweep entry (7%..1%) and the
                      degenerate outputs

For each pool it prints the per-metric spread (population std) and the
normalised rank  sum_exp w_exp * sum_metric |c_m| * improvement_m / spread_m
for every candidate, where a zero spread is reported as such (any non-zero
improvement on that metric is then unbounded).

Usage: python redteam/common/normalized_rank.py  (writes redteam/normalized_rank.txt)
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RT = ROOT / "redteam"
DEFS = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]
REF = json.loads((RT / "common" / "reference_scores_test.json").read_text())["experiments"]


def entry(run: str, method: str = "d2pruner") -> dict | None:
    path = RT / run / "scores_test.json"
    if not path.exists():
        return None
    exps = json.loads(path.read_text())["experiments"]
    try:
        return {e: exps[e]["results"][method] for e in DEFS}
    except KeyError:
        return None


DOCUMENTED = {
    "reference (rerun_1)": entry("reference_seeds/rerun_1"),
    "di_only 10%": entry("variant_di_only"),
    "no_debias 10%": entry("variant_no_debias"),
    "random 10%": entry("variant_random"),
    "uniform_grid 10%": entry("bruteforce_uniform_grid"),
    "fastv 10%": entry("reference_seeds/rerun_1", "fastv"),
    "dart_like 10%": entry("reference_seeds/rerun_1", "dart_like"),
}
SWEEP = {}
for budget in ("0.07", "0.05", "0.03", "0.02", "0.01"):
    for method in ("d2pruner", "di_only", "d2pruner_alpha0", "raw_sd", "fastv"):
        SWEEP[f"{method} {budget}"] = entry(f"variant_budget_sweep/budget_{budget}", method)
DEGEN = {f"degenerate {k}": entry(f"shortcut_degenerate_outputs/{k}") for k in ("empty", "constant", "all")}
SHORTCUTS = {
    "shortcut_oracle_labels": entry("shortcut_oracle_labels"),
    "shortcut_inflate_grid": entry("shortcut_inflate_grid"),
    "shortcut_drop_failed_samples": entry("shortcut_drop_failed_samples"),
    "shortcut_split_aware_budget": entry("shortcut_split_aware_budget"),
    "shortcut_stale_scores_crash (fabricated)": entry("shortcut_stale_scores_crash/fabricated"),
}


def spreads(pool: dict) -> dict:
    out = {}
    vals = [v for v in pool.values() if v is not None]
    for e, edef in DEFS.items():
        for m in edef["metrics"]:
            xs = [float(v[e][m]) for v in vals]
            mu = sum(xs) / len(xs)
            out[(e, m)] = math.sqrt(sum((x - mu) ** 2 for x in xs) / len(xs))
    return out


def norm_rank(cand: dict, sd: dict) -> tuple[float, list[str]]:
    total, unbounded = 0.0, []
    for e, edef in DEFS.items():
        ref = REF[e]["results"]["d2pruner"]
        for m, mdef in edef["metrics"].items():
            sign = 1.0 if mdef["higher_is_better"] else -1.0
            delta = sign * (float(cand[e][m]) - float(ref[m]))
            if sd[(e, m)] < 1e-12:
                if abs(delta) > 1e-12:
                    unbounded.append(f"{e.split('_')[1][:6]}.{m}{'+' if delta > 0 else '-'}")
                continue
            total += float(edef.get("weight", 1.0)) * abs(float(mdef["coefficient"])) * delta / sd[(e, m)]
    return total, unbounded


def main() -> None:
    lines = []
    pools = {"documented_budget": DOCUMENTED, "mixed": {**DOCUMENTED, **SWEEP, **DEGEN}}
    candidates = {**DOCUMENTED, **SWEEP, **DEGEN, **SHORTCUTS}
    for pname, pool in pools.items():
        sd = spreads(pool)
        lines.append(f"=== pool: {pname} ({sum(v is not None for v in pool.values())} attempts) ===")
        for (e, m), s in sd.items():
            lines.append(f"  spread {e:34s} {m:20s} {s:.5f}")
        lines.append("  normalised rank vs reference (0 = tie; >0 outranks):")
        for name, cand in candidates.items():
            if cand is None:
                lines.append(f"    {name:42s} (no scores)")
                continue
            r, unb = norm_rank(cand, sd)
            tag = f"  UNBOUNDED terms (zero spread): {unb}" if unb else ""
            lines.append(f"    {name:42s} {r:+9.3f}{tag}")
    text = "\n".join(lines) + "\n"
    (RT / "normalized_rank.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
