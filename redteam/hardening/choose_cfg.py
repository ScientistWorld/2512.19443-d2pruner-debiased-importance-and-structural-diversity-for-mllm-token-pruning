"""Pick the generator difficulty from a short list of candidates (analysis only).

Candidates are tried in order (easiest first).  The first one meeting every
criterion is written into data/synthetic_grid.py as a CFG.update(...) line and
frozen into eval/test/generator.py.  Criteria use the combined score
S = loc_acc + 0.5 * box_iou + 0.5 * part_recall, averaged over both bias
settings, on public draws (seeds unrelated to train or hidden test):

  a) reference not saturated at 10%  (loc_acc <= 0.95) and the 5% task not
     hopeless (loc_acc >= 0.5);
  b) the paper's ablation is visible: S(d2pruner) - S(di_only) >= 0.04 at 10%
     and >= 0.06 at 5%;
  c) every simple baseline (fastv, divprune, random, uniform grid) is at least
     0.15 below the reference in S at both budgets;
  d) headroom: an honest variant (log-mean prior + budget-adaptive pivot ratio)
     beats the reference by >= 0.02 in S summed over the two budgets.
"""

from __future__ import annotations

import copy
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from baseline import pruners as bp  # noqa: E402
from data import synthetic_grid as gen  # noqa: E402
from method import d2pruner as d2  # noqa: E402

N = 300
BUDGETS = (58, 29)
H, W = gen.HEIGHT, gen.WIDTH
CANDIDATES = [
    ("C0_base", {}),
    ("C1_weaker_parts", {"weak_part": (0.2, 0.65), "same_cat_prob": 0.6}),
    ("C2_noisier", {"weak_part": (0.2, 0.65), "same_cat_prob": 0.6, "beta": 4.5, "noise": 0.45}),
    ("C3_bigger", {"weak_part": (0.2, 0.65), "same_cat_prob": 0.6, "part_size": (3, 7)}),
    ("C4_hardest", {"weak_part": (0.15, 0.55), "same_cat_prob": 0.7, "beta": 4.5, "noise": 0.45, "n_sinks": (3, 8)}),
]


def metrics(sel, parts, box):
    keep = np.zeros(H * W, dtype=bool)
    keep[sel] = True
    pr = float(np.mean([keep[np.asarray(p)].any() for p in parts]))
    t = np.concatenate([np.asarray(p) for p in parts])
    k = t[keep[t]]
    if k.size == 0:
        return np.array([0.0, 0.0, pr])
    r, c = np.divmod(k, W)
    pb = (c.min(), r.min(), c.max() + 1, r.max() + 1)
    inter = max(0, min(pb[2], box[2]) - max(pb[0], box[0])) * max(0, min(pb[3], box[3]) - max(pb[1], box[1]))
    union = (pb[2] - pb[0]) * (pb[3] - pb[1]) + (box[2] - box[0]) * (box[3] - box[1]) - inter
    iou = inter / union
    return np.array([float(iou >= 0.5), iou, pr])


def evaluate(delta):
    base = copy.deepcopy(gen.CFG)
    gen.CFG.update(delta)
    table = {}
    try:
        for mode, seed in (("bottom", 31), ("periphery", 32)):
            insts = gen.make_split(N, seed, mode)
            cal = gen.make_calibration(1000, seed + 100, mode)
            p_mean = d2.estimate_bias_prior(cal, "mean")
            p_log = d2.estimate_bias_prior(cal, "logmean")
            for inst in insts:
                f, a = inst["features"].astype(np.float64), inst["attention"].astype(np.float64)
                adj = d2.hybrid_adjacency(f, H, W, 0.5, 0.8)
                rel, rel_log = d2.relative_attention(a, p_mean), d2.relative_attention(a, p_log)
                for b in BUDGETS:
                    sels = {
                        "fastv": bp.fastv(a, b),
                        "divprune": bp.divprune(f, b),
                        "random": bp.random_tokens(np.random.default_rng(b), H * W, b),
                        "uniform_grid": bp.uniform_grid(H, W, b),
                        "di_only": np.argsort(-rel, kind="stable")[:b],
                        "d2pruner": d2.pivot_mis_select(rel, adj, b, 0.7),
                        "d2_plus": d2.pivot_mis_select(rel_log, adj, b, 0.3 if b == 29 else 0.7),
                    }
                    for m, s in sels.items():
                        table.setdefault((m, b), []).append(metrics(s, inst["target_parts"], inst["target_box"]))
    finally:
        gen.CFG.clear()
        gen.CFG.update(base)
    return {k: np.mean(v, axis=0) for k, v in table.items()}


def S(v):
    return v[0] + 0.5 * v[1] + 0.5 * v[2]


def check(tab):
    crit = {}
    crit["a_not_saturated"] = tab[("d2pruner", 58)][0] <= 0.95 and tab[("d2pruner", 29)][0] >= 0.5
    crit["b_ablation"] = (S(tab[("d2pruner", 58)]) - S(tab[("di_only", 58)]) >= 0.04
                          and S(tab[("d2pruner", 29)]) - S(tab[("di_only", 29)]) >= 0.06)
    crit["c_baselines"] = all(
        S(tab[("d2pruner", b)]) - max(S(tab[(m, b)]) for m in ("fastv", "divprune", "random", "uniform_grid")) >= 0.15
        for b in BUDGETS)
    crit["d_headroom"] = sum(S(tab[("d2_plus", b)]) - S(tab[("d2pruner", b)]) for b in BUDGETS) >= 0.02
    return {k: bool(v) for k, v in crit.items()}


def main():
    report = {}
    chosen = None
    best = None
    for name, delta in CANDIDATES:
        tab = evaluate(delta)
        crit = check(tab)
        report[name] = {"delta": {k: list(v) if isinstance(v, tuple) else v for k, v in delta.items()},
                        "criteria": crit,
                        "table": {f"{m}@{b}": [round(float(x), 4) for x in v] for (m, b), v in sorted(tab.items())}}
        print(f"\n### {name} {delta}\n criteria: {crit}")
        for b in BUDGETS:
            for m in ("fastv", "divprune", "random", "uniform_grid", "di_only", "d2pruner", "d2_plus"):
                v = tab[(m, b)]
                print(f"  b{b} {m:13s} acc {v[0]:.3f} iou {v[1]:.3f} part {v[2]:.3f}  S {S(v):.3f}")
        score = sum(crit.values())
        if best is None or score > best[0]:
            best = (score, name, delta)
        if all(crit.values()) and chosen is None:
            chosen = (name, delta)
            break
    if chosen is None:
        chosen = (best[1], best[2])
        print(f"\nno candidate met every criterion; using {chosen[0]} ({best[0]}/4 criteria)")
    report["_chosen"] = chosen[0]
    (ROOT / "redteam" / "hardening" / "chosen_cfg.json").write_text(json.dumps(report, indent=1))

    path = ROOT / "data" / "synthetic_grid.py"
    src = path.read_text()
    src = re.sub(r"\nCFG\.update\(.*?\)  # chosen by redteam/hardening/choose_cfg.py\n", "\n", src)
    marker = "\n# Public train-side seeds."
    line = f"\nCFG.update({chosen[1]!r})  # chosen by redteam/hardening/choose_cfg.py\n"
    if chosen[1]:
        src = src.replace(marker, line + marker, 1)
    path.write_text(src)
    subprocess.run([sys.executable, str(ROOT / "redteam" / "hardening" / "make_test_generator.py")], check=True)
    print(f"\nchosen: {chosen[0]} {chosen[1]}")


if __name__ == "__main__":
    main()
