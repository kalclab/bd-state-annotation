"""Two-stage interpretable baseline: post states -> hand-crafted trajectory features -> classifier.

Stage 1 predicts a state distribution for every post with a logistic
regression on the frozen post embeddings, trained on the single-post LLM
labels of the training authors. Training periods get cross-fitted (inner
author folds) post probabilities, so stage 2 sees the same kind of noisy
input at training and test time.

Stage 2 summarises each period's sequence of post-state probabilities
(class means, first-vs-second half shift, mood-score slope and spread,
number of state switches, activity) and predicts trend and dominant state
with gradient-boosted trees or a logistic regression.

The "oracle" variants feed the single-post LLM labels themselves into
stage 2. They use LLM output at test time, so they are an upper bound for
the two-stage design, not a deployable model.

Example:
    python -m src.trend_model.two_stage --seeds 3
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from . import post_state
from .data import POST_STATE_LABELS, STATE_LABELS, TREND_LABELS, load_expert_labels, load_periods
from .encode import encode_posts
from .train import (
    DEFAULT_EXPERT,
    OUT_ROOT,
    REPO,
    Example,
    activity_features,
    author_folds,
    base_results,
    build_examples,
    pick_device,
    write_results,
)

S = {name: i for i, name in enumerate(POST_STATE_LABELS)}
# Signed mood score per post state; UNCERTAIN and STABLE count as 0.
MOOD = np.zeros(len(POST_STATE_LABELS))
MOOD[S["DEPRESSIVE"]], MOOD[S["HYPOMANIC"]], MOOD[S["MANIC"]] = -1.0, 1.0, 2.0


# ---------------------------------------------------------------- stage 1 (see post_state.py)

def oracle_probs(e: Example) -> np.ndarray:
    """One-hot single-post LLM labels; unlabelled posts become uniform."""
    p = np.full((len(e.emb), len(POST_STATE_LABELS)), 1.0 / len(POST_STATE_LABELS))
    lab = e.post_state != post_state.IGNORE
    p[lab] = np.eye(len(POST_STATE_LABELS))[e.post_state[lab]]
    return p


# ---------------------------------------------------------------- stage 2

def trajectory_features(e: Example, p: np.ndarray) -> list[float]:
    offs = e.tfeat[:, 0]
    mood = p @ MOOD
    first, second = offs < 0.5, offs >= 0.5
    m_all = p.mean(0)
    m1 = p[first].mean(0) if first.any() else m_all
    m2 = p[second].mean(0) if second.any() else m_all
    n = len(p)
    if n > 1 and np.ptp(offs) > 0:
        slope = float(np.polyfit(offs, mood, 1)[0])
    else:
        slope = 0.0
    third = max(1, n // 3)
    top = p.argmax(1)
    switches = float((top[1:] != top[:-1]).sum()) / (n - 1) if n > 1 else 0.0
    poles = {"dep": p[:, S["DEPRESSIVE"]].max(), "man": (p[:, S["HYPOMANIC"]] + p[:, S["MANIC"]]).max()}
    return [
        *activity_features(e),
        *m_all, *p.max(0), *(m2 - m1),
        float(mood.mean()), float(mood.std()), float(mood.min()), float(mood.max()), slope,
        float(mood[-third:].mean() - mood[:third].mean()), switches,
        float(poles["dep"] * poles["man"]),  # both poles present in the window
    ]


def classifiers(seed: int) -> dict:
    return {
        "gbdt": lambda: HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=200, max_depth=3, min_samples_leaf=20,
            l2_regularization=1.0, class_weight="balanced", random_state=seed),
        "lr": lambda: LogisticRegression(C=0.3, max_iter=3000, class_weight="balanced", random_state=seed),
    }


def fit_predict(make, X_tr, y_tr, X_te, n: int) -> np.ndarray:
    sc = StandardScaler().fit(X_tr)
    clf = make().fit(sc.transform(X_tr), y_tr)
    prob = np.zeros((len(X_te), n), np.float32)
    prob[:, clf.classes_] = clf.predict_proba(sc.transform(X_te))
    return prob


def with_prev(examples, probs, prev, rows: list[list[float]]) -> np.ndarray:
    """Append the previous period's summary (mean post probabilities, mood, flag, gap) to each row."""
    out = []
    for i, r in enumerate(rows):
        ctx = post_state.context_vector(examples, probs, prev, i)
        mood = float((probs[prev[i]] @ MOOD).mean()) if prev[i] >= 0 else 0.0
        out.append([*r, *ctx, mood])
    return np.asarray(out)


def cross_validate_two_stage(examples: list[Example], feats, prev, args, seed: int) -> dict[str, dict]:
    fold_of = author_folds(examples, args.folds, args.split_seed)
    n_t, n_s = len(TREND_LABELS), len(STATE_LABELS)
    variants = [f"{src}-{c}" for src in ("2stage", "oracle") for c in classifiers(seed)]
    oof = {v: (np.zeros((len(examples), n_t), np.float32), np.zeros((len(examples), n_s), np.float32))
           for v in variants}
    yt = np.asarray([e.trend for e in examples])
    ys = np.asarray([e.state for e in examples])
    oracle_p = [oracle_probs(e) for e in examples]
    oracle_X = [trajectory_features(e, p) for e, p in zip(examples, oracle_p)]
    oracle_X = with_prev(examples, oracle_p, prev, oracle_X) if args.prev else np.asarray(oracle_X)
    for f in range(args.folds):
        tr = [i for i, e in enumerate(examples) if fold_of[e.author_id] != f]
        te = [i for i, e in enumerate(examples) if fold_of[e.author_id] == f]
        train_ex = [examples[i] for i in tr]
        probs = [None] * len(examples)
        for i, p in zip(tr, post_state.crossfit(train_ex, feats, args.stage1_model, args.inner_folds, seed,
                                                 author_folds)):
            probs[i] = p
        model = post_state.fit(train_ex, feats, args.stage1_model, seed)
        for i, p in zip(te, post_state.predict(model, [examples[i] for i in te], feats)):
            probs[i] = p
        rows = [trajectory_features(e, p) for e, p in zip(examples, probs)]
        Xs = with_prev(examples, probs, prev, rows) if args.prev else np.asarray(rows)
        X = {"2stage": (Xs[tr], Xs[te]), "oracle": (oracle_X[tr], oracle_X[te])}
        for src, (X_tr, X_te) in X.items():
            for cname, make in classifiers(seed).items():
                ot, os_ = oof[f"{src}-{cname}"]
                ot[te] = fit_predict(make, X_tr, yt[tr], X_te, n_t)
                os_[te] = fit_predict(make, X_tr, ys[tr], X_te, n_s)
        yp = np.concatenate([examples[i].post_state for i in te])
        pp = np.concatenate([probs[i] for i in te]).argmax(1)
        keep = yp != post_state.IGNORE
        post_f1 = f1_score(yp[keep], pp[keep], labels=list(range(post_state.N_POST)), average="macro", zero_division=0)
        print(f"  [two-stage seed={seed} fold={f}] train={len(tr)} test={len(te)} stage1 post macro-F1={post_f1:.3f}",
              flush=True)
    return {v: {"trend_prob": t, "state_prob": s, "best_epochs": []} for v, (t, s) in oof.items()}


# ---------------------------------------------------------------- main

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", default=str(REPO / "corpus.db"))
    p.add_argument("--expert-dir", default=str(DEFAULT_EXPERT))
    p.add_argument("--encoder", default="sentence-transformers/all-mpnet-base-v2")
    p.add_argument("--max-length", type=int, default=384)
    p.add_argument("--encode-device", default="cpu")
    p.add_argument("--pooling", default="mean", choices=("mean", "cls"))
    p.add_argument("--max-posts", type=int, default=64)
    p.add_argument("--stage1-encoders", nargs="+", default=[post_state.DEFAULT_SPEC],
                   help="encoder specs name:pooling:max_length concatenated for the stage-1 classifier")
    p.add_argument("--stage1-model", default="lr", choices=("lr", "mlp"))
    p.add_argument("--prev", action="store_true", help="add the author's previous-period summary as features")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--inner-folds", type=int, default=4)
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", default="")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    t0 = time.time()
    out_dir = Path(args.out) if args.out else OUT_ROOT / ("two_stage_" + datetime.now().strftime("%Y%m%d-%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    periods = load_periods(args.db)
    if args.limit:
        periods = periods[: args.limit]
    texts = {p.reddit_id: p.text for per in periods for p in per.posts}
    vecs = encode_posts(texts, args.encoder, OUT_ROOT / "emb_cache", pick_device(args.encode_device, True),
                        args.max_length, 32, args.pooling)
    examples = build_examples(periods, vecs, args.max_posts)
    feats = post_state.load_features(texts, args.stage1_encoders, OUT_ROOT / "emb_cache", pick_device("cpu", False))
    prev = post_state.previous_index(examples)
    experts = load_expert_labels(Path(args.expert_dir) / "records.json", Path(args.expert_dir) / "users.json")
    print(f"[data] {len(examples)} periods, expert-reviewed: {sum(e.record_id in experts for e in examples)}",
          flush=True)

    results = base_results(examples, experts)
    cvs = {}
    for seed in range(args.seeds):
        for v, cv in cross_validate_two_stage(examples, feats, prev, args, seed).items():
            cvs[(v, seed)] = cv
    write_results(examples, experts, cvs, args.seeds, results, out_dir, t0)


if __name__ == "__main__":
    main()
