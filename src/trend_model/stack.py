"""Late fusion of saved out-of-fold predictions by a user-grouped stacking classifier.

Inputs are specs "<run dir>:<head>" as in evaluate.py. For every spec the
seed-averaged log-probabilities of both tasks are concatenated into one
feature vector per period. A multinomial logistic regression per task is
then fit in the same user folds as the base models (author_folds with
--split-seed): the stacker for fold f only sees the periods of the other
folds, whose base predictions are themselves out-of-fold. This is ordinary
(not nested) stacking: those base predictions come from models that were
trained or early-stopped on fold f's users, so fold f's labels reach the
stacker indirectly. "mean" is the plain average of the inputs'
probabilities, for reference.

Writes oof_probs.npz and oof_predictions.csv (heads "stack" and "mean") that
evaluate.py can read.

Example:
    python -m src.trend_model.stack lora_current:llm_lora lora_prior:llm_lora --out lora_fused
"""
from __future__ import annotations

import argparse
import csv
import json
from types import SimpleNamespace

import numpy as np
from sklearn.linear_model import LogisticRegression

from .data import STATE_LABELS, TREND_LABELS
from .evaluate import TASKS, align, load_spec, run_dir
from .train import author_folds


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("specs", nargs="+", help="run_dir:head")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--C", type=float, default=1.0)
    p.add_argument("--balanced", action="store_true", help="class_weight='balanced' in the stacker")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)

    specs = [load_spec(s) for s in args.specs]
    ids, authors, y = align(specs)
    X = np.concatenate([np.log(np.clip(s["probs"][t].mean(0), 1e-6, 1.0)) for s in specs for t in TASKS], axis=1)
    fold_of = author_folds([SimpleNamespace(author_id=int(a)) for a in authors], args.folds, args.split_seed)
    fold = np.asarray([fold_of[int(a)] for a in authors])

    out = {}
    for task, labels in TASKS.items():
        prob = np.zeros((len(ids), len(labels)), np.float32)
        for f in range(args.folds):
            tr, te = fold != f, fold == f
            clf = LogisticRegression(C=args.C, max_iter=5000, class_weight="balanced" if args.balanced else None)
            clf.fit(X[tr], y[task][tr])
            prob[np.ix_(te, clf.classes_)] = clf.predict_proba(X[te])
        out[f"stack|0|{task}"] = prob
        out[f"mean|0|{task}"] = np.mean([s["probs"][task].mean(0) for s in specs], axis=0).astype(np.float32)

    d = run_dir(args.out)
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / "oof_probs.npz", record_id=ids, **out)
    lab = specs[0]["labels"]
    with open(d / "oof_predictions.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["head", "seed", "record_id", "author_id", "trend_silver", "trend_pred",
                    "state_silver", "state_pred", "expert_reviewed"])
        for head in ("stack", "mean"):
            pt, ps = out[f"{head}|0|trend"].argmax(1), out[f"{head}|0|state"].argmax(1)
            for i, r in enumerate(ids):
                w.writerow([head, 0, int(r), lab[r][0], TREND_LABELS[lab[r][1]], TREND_LABELS[pt[i]],
                            STATE_LABELS[lab[r][2]], STATE_LABELS[ps[i]], ""])
    (d / "config.json").write_text(json.dumps(vars(args), indent=2))
    print(f"stacked {len(args.specs)} inputs over {len(ids)} periods -> {d}")


if __name__ == "__main__":
    main()
