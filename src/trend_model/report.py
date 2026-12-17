"""Summarise one or more runs from their out-of-fold prediction files.

Recomputes every metric from ``oof_predictions.csv`` so that runs produced by
``train.py`` and ``finetune.py`` are scored identically,
against each doctor separately and against the periods where both doctors
agree (trend comparisons drop the doctors' UNCERTAIN, as in train.expert_metrics).
The 95% CIs of the doctor views resample the reviewed periods.

Example:
    python -m src.trend_model.report runs/trend_model/base runs/trend_model/modernbert
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

from .data import STATE_LABELS, TREND_LABELS, load_expert_labels
from .train import DEFAULT_EXPERT

def agree(pred, ref):
    if not ref:
        return float("nan"), float("nan"), 0
    k = cohen_kappa_score(pred, ref) if len(set(pred) | set(ref)) > 1 else float("nan")
    return float(accuracy_score(ref, pred)), float(k), len(ref)


def expert_views(rows, experts):
    """rows: list of dicts with record_id, trend_pred, state_pred. Returns flat metric dict."""
    out = {}
    for who in ("A", "B", "agree"):
        st_p, st_r, tr_p, tr_r = [], [], [], []
        for r in rows:
            lab = experts.get(r["record_id"]) or {}
            if who == "agree":
                if "A" not in lab or "B" not in lab:
                    continue
                d = lab["A"]["dominant"] if lab["A"]["dominant"] == lab["B"]["dominant"] else None
                t = lab["A"]["trend"] if lab["A"]["trend"] == lab["B"]["trend"] else None
            else:
                if who not in lab:
                    continue
                d, t = lab[who]["dominant"], lab[who]["trend"]
            if d is not None:
                st_p.append(r["state_pred"]); st_r.append(d)
            if t is not None and t != "UNCERTAIN":
                tr_p.append(r["trend_pred"]); tr_r.append(t)
        for name, (p, ref) in {"state": (st_p, st_r), "trend": (tr_p, tr_r)}.items():
            acc, k, n = agree(p, ref)
            out[f"{who}_{name}_acc"], out[f"{who}_{name}_kappa"], out[f"{who}_{name}_n"] = acc, k, n
    return out


def silver_view(rows):
    yt = [TREND_LABELS.index(r["trend_silver"]) for r in rows]
    pt = [TREND_LABELS.index(r["trend_pred"]) for r in rows]
    ys = [STATE_LABELS.index(r["state_silver"]) for r in rows]
    ps = [STATE_LABELS.index(r["state_pred"]) for r in rows]
    f = lambda y, p, n: float(f1_score(y, p, labels=list(range(n)), average="macro", zero_division=0))
    per_t = f1_score(yt, pt, labels=list(range(len(TREND_LABELS))), average=None, zero_division=0)
    out = {"trend_f1": f(yt, pt, len(TREND_LABELS)), "state_f1": f(ys, ps, len(STATE_LABELS)),
           "trend_acc": float(accuracy_score(yt, pt)), "state_acc": float(accuracy_score(ys, ps))}
    out.update({f"trend_f1_{c}": float(v) for c, v in zip(TREND_LABELS, per_t)})
    return out


def load_runs(run_dir: Path):
    by = defaultdict(list)
    with open(run_dir / "oof_predictions.csv") as fh:
        for r in csv.DictReader(fh):
            r["record_id"] = int(r["record_id"])
            by[(r["head"], r["seed"])].append(r)
    return by


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--expert-dir", default=str(DEFAULT_EXPERT))
    ap.add_argument("--json", default="", help="write the summary table here")
    ap.add_argument("--bootstrap", type=int, default=2000, help="resamples for 95%% CIs of the expert views (0 = off)")
    args = ap.parse_args(argv)
    experts = load_expert_labels(Path(args.expert_dir) / "records.json", Path(args.expert_dir) / "users.json")

    table, seed_rows, ref_ids = {}, {}, None
    for run in args.runs:
        for (head, seed), rows in load_runs(Path(run)).items():
            ids = sorted(r["record_id"] for r in rows)
            if ref_ids is None:
                ref_ids = ids
            # Never compare runs scored on different periods (--limit / --only-folds runs).
            assert ids == ref_ids, f"{run}/{head}/seed{seed} covers {len(ids)} periods, expected {len(ref_ids)}"
            m = silver_view(rows) | expert_views(rows, experts)
            name = f"{Path(run).name}/{head}"
            table.setdefault(name, []).append(m)
            seed_rows.setdefault(name, []).append([r for r in rows if r["record_id"] in experts])

    # Reference rows: the LLM silver labels themselves and the majority class.
    any_rows = next(iter(load_runs(Path(args.runs[0])).values()))
    llm = [dict(r, trend_pred=r["trend_silver"], state_pred=r["state_silver"]) for r in any_rows]
    table["reference/LLM silver"] = [silver_view(llm) | expert_views(llm, experts)]
    top = lambda col: max({r[col] for r in any_rows}, key=[r[col] for r in any_rows].count)
    maj = [dict(r, trend_pred=top("trend_silver"), state_pred=top("state_silver")) for r in any_rows]
    table["reference/majority"] = [silver_view(maj) | expert_views(maj, experts)]

    summary = {}
    for name, ms in table.items():
        summary[name] = {k: (float(np.nanmean([m[k] for m in ms])),
                             float(np.nanstd([m[k] for m in ms], ddof=1)) if len(ms) > 1 else float("nan"), len(ms))
                         for k in ms[0]}
    cols = [("trend_f1", "trend F1"), ("state_f1", "state F1"), ("A_state_acc", "A state"),
            ("B_state_acc", "B state"), ("agree_state_acc", "agr state"),
            ("A_trend_acc", "A trend"), ("B_trend_acc", "B trend"), ("agree_trend_acc", "agr trend")]
    print(f"{'run':<34}" + "".join(f"{c[1]:>13}" for c in cols))
    for name, s in summary.items():
        cells = []
        for k, _ in cols:
            mu, sd, n = s[k]
            cells.append(f"{mu:.3f}±{sd:.3f}" if n > 1 else f"{mu:.3f}")
        print(f"{name:<34}" + "".join(f"{c:>13}" for c in cells))
    ns = next(iter(summary.values()))
    print("n:", {k: int(ns[k][0]) for k in ns if k.endswith("_n")})
    # Bootstrap over the 50 expert-reviewed periods (seed-averaged accuracy).
    cis = {}
    if args.bootstrap:
        keys = ["A_state_acc", "B_state_acc", "agree_state_acc",
                "A_trend_acc", "B_trend_acc", "agree_trend_acc"]
        rng = np.random.default_rng(42)
        rids = sorted(set(experts) & set(ref_ids))
        draws = [rng.choice(len(rids), len(rids)) for _ in range(args.bootstrap)]
        for name, per_seed in seed_rows.items():
            by_id = [{r["record_id"]: r for r in rows} for rows in per_seed]
            vals = {k: [] for k in keys}
            for d in draws:
                ids = [rids[i] for i in d]
                ms = [expert_views([b[i] for i in ids], experts) for b in by_id]
                for k in keys:
                    vals[k].append(np.nanmean([m[k] for m in ms]))
            cis[name] = {k: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) for k, v in vals.items()}
        print("\n95% bootstrap CI (expert views):")
        for name, c in cis.items():
            print(f"{name:<34}" + "".join(f"{k.replace('_acc',''):>17}[{lo:.2f},{hi:.2f}]" for k, (lo, hi) in c.items()))
    if args.json:
        Path(args.json).write_text(json.dumps({"summary": summary, "ci": cis}, indent=2))


if __name__ == "__main__":
    main()
