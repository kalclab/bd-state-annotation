"""Compare saved out-of-fold predictions with user-level uncertainty.

Each spec is "<run dir>:<head>", where the run dir (absolute, or relative to
runs/trend_model) holds the oof_probs.npz and oof_predictions.csv
written by train.py, two_stage.py, finetune.py or stack.py. The predicted
probabilities of all seeds of a head are averaged before scoring.

Reported per spec:
  * macro-F1 of the seed-averaged prediction and the mean macro-F1 over seeds
  * threshold-free scores: macro average precision (AP) over the classes and
    AUROC / AP of "any trend" (1 - P(NO_TREND))
  * a 95% interval for the macro-F1 from a bootstrap over users

and, against the baseline spec, the paired difference of the seed-averaged
macro-F1 with a 95% interval and P(diff > 0), resampling users (the unit of
the cross-validation split) rather than periods.

Example:
    python -m src.trend_model.evaluate --baseline base:transformer \
        qwen4b_parent:ens lora_current:llm_lora
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from .data import STATE_LABELS, TREND_LABELS

OUT_ROOT = Path(__file__).resolve().parents[2] / "runs" / "trend_model"
TASKS = {"trend": TREND_LABELS, "state": STATE_LABELS}


def run_dir(name: str) -> Path:
    p = Path(name)
    return p if p.is_absolute() or p.exists() else OUT_ROOT / name


def load_labels(d: Path) -> dict[int, tuple[int, int, int]]:
    """record_id -> (author_id, trend index, state index) from oof_predictions.csv."""
    out = {}
    with open(d / "oof_predictions.csv") as fh:
        for r in csv.DictReader(fh):
            rid = int(r["record_id"])
            if rid not in out:
                out[rid] = (int(r["author_id"]), TREND_LABELS.index(r["trend_silver"]),
                            STATE_LABELS.index(r["state_silver"]))
    return out


def load_spec(spec: str) -> dict:
    name, head = spec.rsplit(":", 1)
    d = run_dir(name)
    z = np.load(d / "oof_probs.npz")
    rid = z["record_id"]
    probs = {}
    for task in TASKS:
        keys = sorted(k for k in z.files if k.startswith(f"{head}|") and k.endswith(f"|{task}"))
        if not keys:
            raise SystemExit(f"{spec}: no '{head}|*|{task}' arrays in {d / 'oof_probs.npz'}")
        probs[task] = np.stack([z[k] for k in keys])  # [seeds, N, C]
    return {"spec": spec, "record_id": rid, "probs": probs, "labels": load_labels(d)}


def align(specs: list[dict]) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Restrict every spec to the records all of them scored; return ids, authors, labels."""
    common = set(specs[0]["record_id"].tolist())
    for s in specs[1:]:
        common &= set(s["record_id"].tolist())
    ids = np.asarray(sorted(common))
    for s in specs:
        pos = {r: i for i, r in enumerate(s["record_id"].tolist())}
        sel = np.asarray([pos[r] for r in ids])
        s["probs"] = {t: p[:, sel] for t, p in s["probs"].items()}
    lab = specs[0]["labels"]
    authors = np.asarray([lab[r][0] for r in ids])
    y = {"trend": np.asarray([lab[r][1] for r in ids]), "state": np.asarray([lab[r][2] for r in ids])}
    return ids, authors, y


def macro_f1(y, pred, n: int) -> float:
    return f1_score(y, pred, labels=list(range(n)), average="macro", zero_division=0)


def macro_ap(y, prob) -> float:
    aps = [average_precision_score(y == c, prob[:, c]) for c in range(prob.shape[1]) if (y == c).any()]
    return float(np.mean(aps))


def point_metrics(s: dict, y: dict) -> dict:
    out = {}
    for task, labels in TASKS.items():
        p = s["probs"][task]
        avg = p.mean(0)
        out[f"{task}_f1_avg"] = macro_f1(y[task], avg.argmax(1), len(labels))
        out[f"{task}_f1_seeds"] = float(np.mean([macro_f1(y[task], q.argmax(1), len(labels)) for q in p]))
        out[f"{task}_ap"] = macro_ap(y[task], avg)
    any_y, any_p = y["trend"] != 0, 1.0 - s["probs"]["trend"].mean(0)[:, 0]
    out["any_trend_auroc"] = float(roc_auc_score(any_y, any_p))
    out["any_trend_ap"] = float(average_precision_score(any_y, any_p))
    return out


def bootstrap(specs: list[dict], base: dict | None, authors, y, n_boot: int, seed: int) -> dict:
    users = np.unique(authors)
    rows = {u: np.flatnonzero(authors == u) for u in users}
    rng = np.random.default_rng(seed)
    pred = {s["spec"]: {t: s["probs"][t].mean(0).argmax(1) for t in TASKS} for s in specs + ([base] if base else [])}
    draws = {s["spec"]: {t: [] for t in TASKS} for s in specs}
    diffs = {s["spec"]: {t: [] for t in TASKS} for s in specs}
    for _ in range(n_boot):
        idx = np.concatenate([rows[u] for u in rng.choice(users, len(users))])
        for task, labels in TASKS.items():
            b = macro_f1(y[task][idx], pred[base["spec"]][task][idx], len(labels)) if base else 0.0
            for s in specs:
                v = macro_f1(y[task][idx], pred[s["spec"]][task][idx], len(labels))
                draws[s["spec"]][task].append(v)
                diffs[s["spec"]][task].append(v - b)
    out = {}
    for s in specs:
        r = {}
        for task in TASKS:
            r[f"{task}_ci"] = np.percentile(draws[s["spec"]][task], [2.5, 97.5]).round(4).tolist()
            if base:
                d = np.asarray(diffs[s["spec"]][task])
                r[f"{task}_diff"] = float(d.mean())
                r[f"{task}_diff_ci"] = np.percentile(d, [2.5, 97.5]).round(4).tolist()
                r[f"{task}_p_gt0"] = float((d > 0).mean())
        out[s["spec"]] = r
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("specs", nargs="+", help="run_dir:head")
    p.add_argument("--baseline", default="", help="run_dir:head to compare against (paired bootstrap)")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", default="", help="also write the numbers to this file")
    args = p.parse_args(argv)

    specs = [load_spec(s) for s in args.specs]
    base = load_spec(args.baseline) if args.baseline else None
    ids, authors, y = align(specs + ([base] if base else []))
    shown = ([base] if base else []) + specs
    points = {s["spec"]: point_metrics(s, y) for s in shown}
    boot = bootstrap(shown, base, authors, y, args.n_boot, args.seed)
    print(f"{len(ids)} periods, {len(np.unique(authors))} users, {args.n_boot} user-bootstrap draws")
    for s in shown:
        m, b = points[s["spec"]], boot[s["spec"]]
        print(f"\n{s['spec']}  (seeds={s['probs']['trend'].shape[0]})")
        for task in TASKS:
            line = (f"  {task:5s} F1 seed-avg {m[f'{task}_f1_avg']:.3f} {b[f'{task}_ci']}  "
                    f"mean-of-seeds {m[f'{task}_f1_seeds']:.3f}  macro-AP {m[f'{task}_ap']:.3f}")
            if base and s is not base:
                line += (f"  | diff {b[f'{task}_diff']:+.3f} {b[f'{task}_diff_ci']} "
                         f"P(>0)={b[f'{task}_p_gt0']:.3f}")
            print(line)
        print(f"  any-trend AUROC {m['any_trend_auroc']:.3f}  AP {m['any_trend_ap']:.3f}")
    if args.json:
        Path(args.json).write_text(json.dumps({"points": points, "bootstrap": boot,
                                               "n_periods": len(ids)}, indent=2))


if __name__ == "__main__":
    main()
