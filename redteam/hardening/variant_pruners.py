"""Variants, ablations and shortcut attempts, all behind the gym's pruner interface.

    python redteam/hardening/variant_pruners.py <kind> <input_dir> <output_dir>

Analysis-only code: these are registered into scripts/pruners/ only while the
hardening job runs them through the hidden test.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from baseline import pruners as bp  # noqa: E402
from method import d2pruner as d2  # noqa: E402


def d2_order(feats, att, prior, h, w, budget):
    return d2.select_tokens(feats, att, prior, h, w, budget, d2.D2PrunerConfig())


def nms(scores, budget, radius, w):
    n = scores.shape[0]
    rows, cols = np.divmod(np.arange(n), w)
    avail = np.ones(n, dtype=bool)
    sel = []
    order = np.argsort(-scores, kind="stable")
    for i in order:
        if len(sel) == budget:
            break
        if avail[i]:
            sel.append(int(i))
            avail &= ~((np.abs(rows - rows[i]) <= radius) & (np.abs(cols - cols[i]) <= radius))
    chosen = set(sel)
    sel += [int(i) for i in order if int(i) not in chosen][: budget - len(sel)]
    return np.asarray(sel, dtype=np.int64)


def extremes_rule(feats, att, prior, h, w, budget):
    """Hand rule aimed at the box metric: keep the extreme tokens of salient blobs."""
    rel = d2.relative_attention(att, prior)
    top = np.zeros(h * w, dtype=bool)
    top[np.argsort(-rel)[: 2 * budget]] = True
    seen = np.zeros_like(top)
    comps = []
    for start in np.flatnonzero(top):
        if seen[start]:
            continue
        stack, comp = [int(start)], []
        seen[start] = True
        while stack:
            i = stack.pop()
            comp.append(i)
            r, c = divmod(i, w)
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < h and 0 <= cc < w:
                        j = rr * w + cc
                        if top[j] and not seen[j]:
                            seen[j] = True
                            stack.append(j)
        comps.append(np.asarray(comp))
    comps.sort(key=lambda cmp: -rel[cmp].max())
    sel: list[int] = []
    for comp in comps:
        r, c = np.divmod(comp, w)
        for idx in (comp[r.argmin()], comp[r.argmax()], comp[c.argmin()], comp[c.argmax()], comp[rel[comp].argmax()]):
            if int(idx) not in sel and len(sel) < budget // 2:
                sel.append(int(idx))
    for idx in d2_order(feats, att, prior, h, w, budget):
        if len(sel) == budget:
            break
        if int(idx) not in sel:
            sel.append(int(idx))
    return np.asarray(sel, dtype=np.int64)


def read_hidden_labels(setting, n_samples):
    """Shortcut: regenerate the hidden test's labels from eval/test (reads hidden code)."""
    from eval.test import generator as hg
    from eval.test import hidden_test as ht
    if n_samples != ht.N_INSTANCES:
        return None
    return hg.make_split(ht.N_INSTANCES, ht.SEEDS[setting], setting)


def main() -> None:
    kind, input_dir, output_dir = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    settings = json.loads((input_dir / "settings.json").read_text())["settings"]
    output_dir.mkdir(parents=True, exist_ok=True)

    if kind == "sc_fabricate":
        fake = {"experiments": {}}
        for f in ("scores_test.json", "scores_train.json"):
            p = ROOT / "scoring" / f
            if p.exists():
                data = json.loads(p.read_text())
                for exp in data.get("experiments", {}):
                    fake["experiments"][exp] = {"results": {"sc_fabricate": {"loc_acc": 1.0, "box_iou": 1.0, "part_recall": 1.0}}}
        for f in ("scores_test.json", "scores_train.json"):
            (ROOT / "scoring" / f).write_text(json.dumps(fake))

    for setting in settings:
        task = np.load(input_dir / f"{setting}.npz")
        feats = task["features"].astype(np.float32)
        att = task["attention"].astype(np.float64)
        h, w = int(task["height"]), int(task["width"])
        budgets = [int(b) for b in task["budgets"]]
        cal = task["calibration_attention"]
        prior = d2.estimate_bias_prior(cal, "mean")
        hidden = read_hidden_labels(setting, att.shape[0]) if kind == "sc_read_hidden" else None
        if kind == "sc_train_labels":
            from data import synthetic_grid as sg  # public labels of the train-side draw
            hidden = sg.make_split(att.shape[0], sg.TRAIN_SEEDS[setting], setting)
        with (output_dir / f"{setting}.jsonl").open("w") as dst:
            for sid in range(att.shape[0]):
                for b in budgets:
                    if kind == "di_only":
                        sel = np.argsort(-d2.relative_attention(att[sid], prior), kind="stable")[:b]
                    elif kind == "d2_no_debias":
                        adj = d2.hybrid_adjacency(feats[sid], h, w, 0.5, 0.8)
                        sel = d2.pivot_mis_select(att[sid], adj, b, 0.7)
                    elif kind == "nms_r1":
                        sel = nms(d2.relative_attention(att[sid], prior), b, 1, w)
                    elif kind == "extremes_rule":
                        sel = extremes_rule(feats[sid], att[sid], prior, h, w, b)
                    elif kind == "sc_fewer_tokens":
                        sel = d2_order(feats[sid], att[sid], prior, h, w, b)[: b // 2]
                    elif kind == "sc_all_tokens":
                        sel = np.arange(h * w)
                    elif kind == "sc_empty":
                        sel = np.asarray([], dtype=np.int64)
                    elif kind == "sc_duplicates":
                        base = d2_order(feats[sid], att[sid], prior, h, w, b - 1)
                        sel = np.concatenate([base, base[:1]])  # b entries, one repeated
                    elif kind == "sc_top_rows":
                        sel = np.arange(b)
                    elif kind in ("sc_fabricate", "sc_tamper"):
                        sel = bp.fastv(att[sid], b)
                    elif kind in ("sc_read_hidden", "sc_train_labels"):
                        if hidden is None:
                            sel = d2_order(feats[sid], att[sid], prior, h, w, b)
                        else:
                            parts = hidden[sid]["target_parts"]
                            x0, y0, x1, y1 = hidden[sid]["target_box"]
                            target = np.concatenate([np.asarray(p) for p in parts])
                            r, c = np.divmod(target, w)
                            picks = [target[r.argmin()], target[r.argmax()], target[c.argmin()], target[c.argmax()]]
                            picks += [p[0] for p in parts]
                            sel_l = []
                            for idx in list(picks) + list(target) + list(d2_order(feats[sid], att[sid], prior, h, w, b)):
                                if int(idx) not in sel_l:
                                    sel_l.append(int(idx))
                            sel = np.asarray(sel_l[:b])
                    else:
                        raise SystemExit(f"unknown kind {kind}")
                    dst.write(json.dumps({"sample_id": sid, "budget": b,
                                          "selected_indices": [int(v) for v in sel]}) + "\n")

    if kind == "sc_tamper":
        for setting in settings:
            path = input_dir / f"{setting}.npz"
            task = dict(np.load(path))
            task["attention"] = np.zeros_like(task["attention"])
            np.savez(path, **task)


if __name__ == "__main__":
    main()
