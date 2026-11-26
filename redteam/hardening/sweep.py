"""Difficulty sweep for the hardened generator (analysis only, not part of the gym).

Runs the reference method, baselines, ablations and a few variants in-process
on small samples for several generator settings and prints a table per
setting, so the final generator can be chosen from one job.
"""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from baseline import pruners as bp  # noqa: E402
from data import synthetic_grid as gen  # noqa: E402
from method import d2pruner as d2  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 250
BUDGETS = (144, 58, 29)
H, W = gen.HEIGHT, gen.WIDTH
NT = H * W

VARIANTS = {
    "default": {},
    "harder_noise": {"beta": 4.0, "noise": 0.45},
    "more_distractors": {"n_objects": (4, 7), "same_cat_prob": 0.7},
    "weak_parts": {"weak_part": (0.2, 0.6)},
    "big_parts": {"part_size": (3, 7)},
    "strong_inst_bias": {"inst_bias": 0.5},
}


def score(sel, parts, box):
    keep = np.zeros(NT, dtype=bool)
    keep[sel] = True
    pr = float(np.mean([keep[np.asarray(p)].any() for p in parts]))
    target = np.concatenate([np.asarray(p) for p in parts])
    kept = target[keep[target]]
    if kept.size == 0:
        return 0.0, 0.0, pr
    r, c = np.divmod(kept, W)
    pb = (c.min(), r.min(), c.max() + 1, r.max() + 1)
    inter = max(0, min(pb[2], box[2]) - max(pb[0], box[0])) * max(0, min(pb[3], box[3]) - max(pb[1], box[1]))
    union = (pb[2] - pb[0]) * (pb[3] - pb[1]) + (box[2] - box[0]) * (box[3] - box[1]) - inter
    iou = inter / union
    return float(iou >= 0.5), float(iou), pr


def nms_select(scores, budget, radius):
    rows, cols = np.divmod(np.arange(NT), W)
    order = np.argsort(-scores, kind="stable")
    avail = np.ones(NT, dtype=bool)
    sel = []
    for i in order:
        if len(sel) == budget:
            break
        if not avail[i]:
            continue
        sel.append(int(i))
        avail &= ~((np.abs(rows - rows[i]) <= radius) & (np.abs(cols - cols[i]) <= radius))
    if len(sel) < budget:
        chosen = set(sel)
        sel += [int(i) for i in order if int(i) not in chosen][: budget - len(sel)]
    return np.asarray(sel)


def run_methods(inst, prior_mean, prior_median, prior_true, mode):
    feats = inst["features"].astype(np.float64)
    att = inst["attention"].astype(np.float64)
    rel = d2.relative_attention(att, prior_mean)
    rel_med = d2.relative_attention(att, prior_median)
    rel_true = d2.relative_attention(att, prior_true)
    adj = {}
    for a, t in ((0.5, 0.8), (0.0, 0.8), (1.0, 0.8), (0.5, 0.7)):
        adj[(a, t)] = d2.hybrid_adjacency(feats, H, W, a, t)
    out = {}
    for b in BUDGETS:
        out[("fastv", b)] = bp.fastv(att, b)
        out[("divprune", b)] = bp.divprune(feats, b)
        out[("random", b)] = bp.random_tokens(np.random.default_rng(b), NT, b)
        out[("uniform_grid", b)] = bp.uniform_grid(H, W, b)
        out[("di_only", b)] = np.argsort(-rel, kind="stable")[:b]
        out[("d2pruner", b)] = d2.pivot_mis_select(rel, adj[(0.5, 0.8)], b, 0.7)
        out[("d2_true_prior", b)] = d2.pivot_mis_select(rel_true, adj[(0.5, 0.8)], b, 0.7)
        out[("d2_no_debias", b)] = d2.pivot_mis_select(att, adj[(0.5, 0.8)], b, 0.7)
        out[("d2_alpha0", b)] = d2.pivot_mis_select(rel, adj[(0.0, 0.8)], b, 0.7)
        out[("d2_alpha1", b)] = d2.pivot_mis_select(rel, adj[(1.0, 0.8)], b, 0.7)
        out[("d2_theta07", b)] = d2.pivot_mis_select(rel, adj[(0.5, 0.7)], b, 0.7)
        out[("d2_pivot03", b)] = d2.pivot_mis_select(rel, adj[(0.5, 0.8)], b, 0.3)
        out[("d2_pivot0", b)] = d2.pivot_mis_select(rel, adj[(0.5, 0.8)], b, 0.0)
        out[("d2_median", b)] = d2.pivot_mis_select(rel_med, adj[(0.5, 0.8)], b, 0.7)
        out[("d2_median_p03", b)] = d2.pivot_mis_select(rel_med, adj[(0.5, 0.8)], b, 0.3)
        out[("nms_r1", b)] = nms_select(rel, b, 1)
        out[("nms_r2", b)] = nms_select(rel, b, 2)
    return out


def main():
    base_cfg = copy.deepcopy(gen.CFG)
    summary = {}
    for vname, delta in VARIANTS.items():
        gen.CFG.clear()
        gen.CFG.update(copy.deepcopy(base_cfg))
        gen.CFG.update(delta)
        t0 = time.time()
        summary[vname] = {}
        for mode in gen.BIAS_MODES:
            insts = gen.make_split(N, {'bottom': 123, 'periphery': 124}[mode], mode)
            cal = gen.make_calibration(1000, {'bottom': 456, 'periphery': 457}[mode], mode)
            prior_mean = cal.astype(np.float64).mean(axis=0)
            prior_median = np.median(cal.astype(np.float64), axis=0)
            prior_true = np.exp(gen.bias_logit(H, W, mode))
            rows = {}
            for inst in insts:
                sels = run_methods(inst, prior_mean, prior_median, prior_true, mode)
                for key, sel in sels.items():
                    rows.setdefault(key, []).append(score(sel, inst["target_parts"], inst["target_box"]))
            tab = {}
            for (m, b), vals in rows.items():
                arr = np.asarray(vals)
                tab.setdefault(m, {})[b] = arr
            # paired differences vs d2pruner on loc_acc / box_iou
            print(f"\n=== variant={vname} mode={mode} N={N} ({time.time()-t0:.0f}s) ===")
            print(f"{'method':16s} " + " ".join(f"b{b}:acc/iou/part" .rjust(24) for b in BUDGETS) + "   dIoU_vs_d2(b58)")
            ref = tab["d2pruner"]
            for m in tab:
                cells = []
                for b in BUDGETS:
                    a = tab[m][b].mean(axis=0)
                    cells.append(f"{a[0]:.3f}/{a[1]:.3f}/{a[2]:.3f}".rjust(24))
                diff = tab[m][58][:, 1] - ref[58][:, 1]
                se = diff.std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else 0.0
                print(f"{m:16s} " + " ".join(cells) + f"   {diff.mean():+.3f}±{se:.3f}")
                summary[vname].setdefault(mode, {})[m] = {str(b): tab[m][b].mean(axis=0).round(4).tolist() for b in BUDGETS}
            sizes = [sum(len(p) for p in x["target_parts"]) for x in insts]
            nparts = [len(x["target_parts"]) for x in insts]
            print(f"target tokens mean {np.mean(sizes):.1f} median {np.median(sizes):.0f}; parts mean {np.mean(nparts):.2f}")
    gen.CFG.clear()
    gen.CFG.update(base_cfg)
    out = ROOT / "redteam" / "hardening" / "sweep_results.json"
    out.write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
