"""Author-grouped cross-validation for the period trend model.

Every period receives an out-of-fold prediction from a model that never saw
any period of the same author. The out-of-fold predictions are scored
against the LLM silver labels (all periods) and against the two doctors
(the 50 expert-reviewed periods). Training is repeated over several seeds
and reported as mean +/- std.

Example:
    python -m src.trend_model.train --head gru transformer mean --seeds 3
"""
from __future__ import annotations

import argparse
import copy
import csv
import dataclasses
import hashlib
import json
import math
import random
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from torch import nn

from .data import (
    N_TIME_FEATURES,
    POST_STATE_LABELS,
    STATE_LABELS,
    TREND_LABELS,
    Period,
    Post,
    load_expert_labels,
    load_periods,
    time_features,
)
from . import post_state
from .encode import encode_posts
from .model import HEADS, TemporalTrendModel

REPO = Path(__file__).resolve().parents[2]
OUT_ROOT = REPO / "runs" / "trend_model"  # ignored by git
DEFAULT_EXPERT = REPO / "data" / "expert_review"
IGNORE = -100
# Signed mood score per post state for the continuous auxiliary targets; UNCERTAIN has no score.
MOOD_SCORE = {"STABLE": 0.0, "DEPRESSIVE": -1.0, "HYPOMANIC": 1.0, "MANIC": 2.0}

CLINICAL_EMBED_INSTRUCT = (
    "Represent this social media post from a user with bipolar disorder by its mood polarity "
    "(depressive, stable, hypomanic, manic), energy/sleep/irritability cues, and any "
    "self-reported mood shift relative to earlier days"
)


@dataclass
class Example:
    record_id: int
    author_id: int
    emb: np.ndarray  # [T, D]
    tfeat: np.ndarray  # [T, F]
    post_state: np.ndarray  # [T], IGNORE where no post label
    trend: int
    state: int
    confidence: float = 1.0
    window_start: float = 0.0
    post_ids: tuple[str, ...] = ()
    prev_emb: np.ndarray | None = None  # [D]
    prev_meta: np.ndarray | None = None  # [2]: [has_prev, log_gap_days]


# ---------------------------------------------------------------- data

def resolve_embed_instruct(spec: str) -> str:
    if not spec:
        return ""
    return CLINICAL_EMBED_INSTRUCT if spec == "clinical" else spec


def format_posts_for_embed(periods: list[Period], parent_chars: int = 0, instruct_spec: str = "") -> tuple[dict[str, str], str]:
    """Format unique posts for embedding and return (texts_by_id, cache_tag)."""
    inst = resolve_embed_instruct(instruct_spec)
    if parent_chars <= 0 and not inst:
        return {p.reddit_id: p.text for per in periods for p in per.posts}, ""

    tag = "fmt" + hashlib.sha1(json.dumps({"p": parent_chars, "i": inst}, sort_keys=True).encode()).hexdigest()[:8]
    texts: dict[str, str] = {}
    for per in periods:
        for p in per.posts:
            if p.reddit_id in texts:
                continue
            if parent_chars > 0:
                if p.is_submission:
                    body = f"[Submission] {p.text}"
                elif p.parent_text:
                    who = "self" if p.parent_by_self else "other"
                    body = f'[Comment replying to {who}: "{p.parent_text[:parent_chars]}"]\n{p.text}'
                else:
                    body = f"[Comment] {p.text}"
            else:
                body = p.text
            if inst:
                body = f"Instruct: {inst}\nQuery:{body}"
            texts[p.reddit_id] = body
    return texts, tag


def build_examples(
    periods: list[Period],
    vecs: dict[str, np.ndarray],
    max_posts: int,
    circadian: bool = False,
) -> list[Example]:
    out = []
    for p in periods:
        posts = p.posts
        if len(posts) > max_posts:
            # Keep the window's shape: evenly subsample while preserving order.
            keep = np.unique(np.linspace(0, len(posts) - 1, max_posts).round().astype(int))
            posts = [posts[i] for i in keep]
        out.append(Example(
            record_id=p.record_id,
            author_id=p.author_id,
            emb=np.stack([vecs[x.reddit_id] for x in posts]).astype(np.float32),
            tfeat=np.asarray(time_features(posts, p.window_start, circadian=circadian), dtype=np.float32),
            post_state=np.asarray(
                [POST_STATE_LABELS.index(x.post_state) if x.post_state else IGNORE for x in posts],
                dtype=np.int64,
            ),
            trend=TREND_LABELS.index(p.trend),
            state=STATE_LABELS.index(p.dominant),
            confidence=p.confidence,
            window_start=p.window_start,
            post_ids=tuple(x.reddit_id for x in posts),
        ))
    return out


def attach_prev_embeddings(examples: list[Example]) -> None:
    """Attach causal prior-window mean post embedding and gap metadata to each Example (zero label leakage)."""
    by_author: dict[int, list[Example]] = {}
    for e in examples:
        by_author.setdefault(e.author_id, []).append(e)
    d = examples[0].emb.shape[1]
    for seq in by_author.values():
        seq.sort(key=lambda e: (e.window_start, e.record_id))
        for k, cur in enumerate(seq):
            if k == 0:
                cur.prev_emb = np.zeros(d, dtype=np.float32)
                cur.prev_meta = np.zeros(2, dtype=np.float32)
            else:
                prv = seq[k - 1]
                m = prv.emb.mean(axis=0).astype(np.float32)
                norm = float(np.linalg.norm(m))
                cur.prev_emb = m / max(norm, 1e-8)
                prv_end = prv.window_start + float(prv.tfeat[-1, 0]) * 14.0 * 86400.0
                gap_days = max((cur.window_start - prv_end) / 86400.0, 0.0)
                cur.prev_meta = np.asarray([1.0, math.log1p(gap_days) / 5.0], dtype=np.float32)


def collate(batch: list[Example], device: torch.device) -> dict[str, torch.Tensor]:
    n, t = len(batch), max(len(e.emb) for e in batch)
    d, f = batch[0].emb.shape[1], batch[0].tfeat.shape[1]
    emb = np.zeros((n, t, d), np.float32)
    tfeat = np.zeros((n, t, f), np.float32)
    mask = np.zeros((n, t), bool)
    post = np.full((n, t), IGNORE, np.int64)
    for i, e in enumerate(batch):
        k = len(e.emb)
        emb[i, :k], tfeat[i, :k], mask[i, :k], post[i, :k] = e.emb, e.tfeat, True, e.post_state
    mood_post, mood_period = mood_targets(batch, t)
    as_t = lambda a: torch.from_numpy(a).to(device)
    out = {
        "mood_post": as_t(mood_post), "mood_period": as_t(mood_period),
        "emb": as_t(emb), "tfeat": as_t(tfeat), "mask": as_t(mask), "post": as_t(post),
        "trend": torch.tensor([e.trend for e in batch], device=device),
        "state": torch.tensor([e.state for e in batch], device=device),
        "conf": torch.tensor([e.confidence for e in batch], dtype=torch.float32, device=device),
    }
    if batch[0].prev_emb is not None and batch[0].prev_meta is not None:
        out["prev_emb"] = as_t(np.stack([e.prev_emb for e in batch]).astype(np.float32))
        out["prev_meta"] = as_t(np.stack([e.prev_meta for e in batch]).astype(np.float32))
    return out


def mood_targets(batch: list[Example], t: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-post signed mood from the post LLM labels (NaN = no score) and, per period, the
    later-minus-earlier shift of mood and its standard deviation (NaN when fewer than two scored posts)."""
    score = np.full(len(POST_STATE_LABELS), np.nan, np.float32)
    for name, v in MOOD_SCORE.items():
        score[POST_STATE_LABELS.index(name)] = v
    post = np.full((len(batch), t), np.nan, np.float32)
    period = np.full((len(batch), 2), np.nan, np.float32)
    for i, e in enumerate(batch):
        lab = e.post_state != IGNORE
        m = np.full(len(e.post_state), np.nan, np.float32)
        m[lab] = score[e.post_state[lab]]
        post[i, : len(m)] = m
        ok = ~np.isnan(m)
        if ok.sum() >= 2:
            y = m[ok]
            h = len(y) // 2
            period[i] = (float(y[len(y) - h:].mean() - y[:h].mean()), float(y.std()))
    return post, period


def masked_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    ok = ~torch.isnan(target)
    if not ok.any():
        return pred.sum() * 0.0
    return ((pred[ok] - target[ok]) ** 2).mean()


def author_folds(examples: list[Example], k: int, seed: int) -> dict[int, int]:
    """Assign authors to k folds, balancing the number of periods per fold."""
    counts: dict[int, int] = {}
    for e in examples:
        counts[e.author_id] = counts.get(e.author_id, 0) + 1
    authors = sorted(counts)
    random.Random(seed).shuffle(authors)
    authors.sort(key=lambda a: -counts[a])  # stable: shuffled order breaks ties
    load, fold_of = [0] * k, {}
    for a in authors:
        f = min(range(k), key=lambda i: load[i])
        fold_of[a] = f
        load[f] += counts[a]
    return fold_of


# ---------------------------------------------------------------- training

def class_weights(labels: list[int], n: int, power: float) -> torch.Tensor:
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=n) + 1.0
    w = (counts.sum() / (n * counts)) ** power
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def sample_class_weights(labels: list[int], n: int, power: float) -> torch.Tensor:
    """Per-class weights normalized so the empirical sample mean over `labels` is 1.0.

    Used with `reduction="none"` so class weighting is invariant to micro-batch size
    (fixing the `batch_size=1` cancellation of `nn.CrossEntropyLoss(weight=..., reduction="mean")`)
    while preserving the epoch-average loss scale of unweighted cross-entropy (`power=0`).
    """
    arr = np.asarray(labels, dtype=np.int64)
    if arr.size == 0 or power == 0.0:
        return torch.ones(n, dtype=torch.float32)
    counts = np.bincount(arr, minlength=n) + 1.0
    w = (counts.sum() / (n * counts)) ** power
    return torch.tensor(w / max(float(w[arr].mean()), 1e-8), dtype=torch.float32)


def weighted_ce(ce: nn.CrossEntropyLoss, logits: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Class-weighted cross entropy with an extra per-sample weight, normalised like the unweighted loss."""
    nll = nn.functional.cross_entropy(logits, y, reduction="none")
    cw = ce.weight[y] if ce.weight is not None else torch.ones_like(nll)
    return (nll * cw * w).sum() / (cw * w).sum()


def sample_weighted_ce(logits: torch.Tensor, y: torch.Tensor, cw: torch.Tensor, label_smoothing: float = 0.0) -> torch.Tensor:
    nll = nn.functional.cross_entropy(logits, y, reduction="none", label_smoothing=label_smoothing)
    return (nll * cw[y]).mean()


def cache_key(args, fields: tuple[str, ...], *parts) -> str:
    """Fingerprint of the settings and the data a cached model was trained on."""
    payload = json.dumps({"args": {k: getattr(args, k, None) for k in fields},
                          "parts": [sorted(map(int, p)) for p in parts]}, sort_keys=True)
    return hashlib.sha1(payload.encode()).hexdigest()


def macro_f1(y_true, y_pred, n: int) -> float:
    return float(f1_score(y_true, y_pred, labels=list(range(n)), average="macro", zero_division=0))


@torch.no_grad()
def predict(model: nn.Module, data: list[Example], device: torch.device, bs: int) -> tuple[np.ndarray, np.ndarray]:
    if not data:
        return np.zeros((0, len(TREND_LABELS)), np.float32), np.zeros((0, len(STATE_LABELS)), np.float32)
    model.eval()
    pt, ps = [], []
    for i in range(0, len(data), bs):
        b = collate(data[i : i + bs], device)
        out = model(b["emb"], b["tfeat"], b["mask"], prev_emb=b.get("prev_emb"), prev_meta=b.get("prev_meta"))
        pt.append(out["trend"].softmax(-1).cpu().numpy())
        ps.append(out["state"].softmax(-1).cpu().numpy())
    return np.concatenate(pt), np.concatenate(ps)


def train_one(train: list[Example], dev: list[Example], args, head: str, device: torch.device, seed: int):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    use_prev = getattr(args, "prev_emb", False)
    emb_drop = getattr(args, "emb_dropout", 0.0)
    ls = getattr(args, "label_smoothing", 0.0)
    cw_mode = getattr(args, "cw_mode", "class")

    model = TemporalTrendModel(
        emb_dim=train[0].emb.shape[1], n_time=train[0].tfeat.shape[1],
        n_trend=len(TREND_LABELS), n_state=len(STATE_LABELS),
        n_post_state=len(POST_STATE_LABELS) if args.post_weight > 0 else 0,
        head=head, hidden=args.hidden, layers=args.layers, dropout=args.dropout,
        emb_dropout=emb_drop, max_posts=args.max_posts,
        trend_mode=args.trend_mode, state_to_trend=args.state_to_trend,
        mood=args.mood_weight > 0, use_prev_emb=use_prev,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1), eta_min=args.lr * 0.05)
             if getattr(args, "cos_lr", False) or not dev else None)

    w_fn = sample_class_weights if cw_mode == "sample" else class_weights
    w_t = w_fn([e.trend for e in train], len(TREND_LABELS), args.cw_power).to(device)
    w_s = w_fn([e.state for e in train], len(STATE_LABELS), args.cw_power).to(device)
    ce_trend = nn.CrossEntropyLoss(weight=w_t, label_smoothing=ls)
    ce_state = nn.CrossEntropyLoss(weight=w_s, label_smoothing=ls)
    post_labels = [int(x) for e in train for x in e.post_state if x != IGNORE]
    ce_post = nn.CrossEntropyLoss(
        weight=class_weights(post_labels or [0], len(POST_STATE_LABELS), args.cw_power).to(device),
        ignore_index=IGNORE,
    )

    best, best_score, bad, best_epoch = None, -1.0, 0, 0
    order = list(range(len(train)))
    for epoch in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(order)
        for i in range(0, len(order), args.batch_size):
            b = collate([train[j] for j in order[i : i + args.batch_size]], device)
            out = model(b["emb"], b["tfeat"], b["mask"], prev_emb=b.get("prev_emb"), prev_meta=b.get("prev_meta"))
            if args.conf_power > 0:
                w = b["conf"].clamp(min=0.05) ** args.conf_power
                loss = (weighted_ce(ce_trend, out["trend"], b["trend"], w)
                        + args.state_weight * weighted_ce(ce_state, out["state"], b["state"], w))
            elif cw_mode == "sample":
                loss = (sample_weighted_ce(out["trend"], b["trend"], w_t, ls)
                        + args.state_weight * sample_weighted_ce(out["state"], b["state"], w_s, ls))
            else:
                loss = ce_trend(out["trend"], b["trend"]) + args.state_weight * ce_state(out["state"], b["state"])
            if "mood_post" in out:
                loss = loss + args.mood_weight * (masked_mse(out["mood_post"], b["mood_post"])
                                                  + masked_mse(out["mood_period"], b["mood_period"]))
            if "post" in out and (b["post"] != IGNORE).any():
                loss = loss + args.post_weight * ce_post(out["post"].flatten(0, 1), b["post"].flatten())
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if sched is not None:
            sched.step()

        if dev:
            pt, ps = predict(model, dev, device, args.batch_size)
            f_t = macro_f1([e.trend for e in dev], pt.argmax(1), len(TREND_LABELS))
            f_s = macro_f1([e.state for e in dev], ps.argmax(1), len(STATE_LABELS))
            score = f_t if args.select_on == "trend" else 0.5 * (f_t + f_s)
            if score > best_score:
                best, best_score, bad, best_epoch = copy.deepcopy(model.state_dict()), score, 0, epoch
            else:
                bad += 1
                if bad >= args.patience:
                    break
        else:
            best_epoch = epoch
            best_score = float("nan")
    if best is not None:
        model.load_state_dict(best)
    return model, best_epoch, best_score


def activity_features(e: Example) -> list[float]:
    """Text-free activity statistics: does the model only learn 'how much was posted'?"""
    n = len(e.emb)
    offsets = e.tfeat[:, 0]
    return [np.log1p(n), float(e.tfeat[:, 2].mean()), float(e.tfeat[:, 3].mean()),
            float(offsets.max() - offsets.min()), float(n == 1)]


def split_authors(examples: list[Example], fold_of: dict[int, int], f: int, seed: int, args) -> tuple[set, set]:
    """Dev and training authors of outer fold f.

    With --dev-frac 0, all non-test authors are used for training (no held-out dev split).
    With --stratify-dev, dev authors are sampled across strata of directional-period density
    so small dev splits never starve rare trend classes.
    With --train-frac, only a fraction of the training authors is kept (learning curve).
    """
    rest_authors = sorted({e.author_id for e in examples if fold_of[e.author_id] != f})
    rng = random.Random(seed * 1000 + f)
    rng.shuffle(rest_authors)
    if args.dev_frac <= 0:
        dev_authors, train_authors = [], rest_authors
    else:
        n_dev = max(1, round(len(rest_authors) * args.dev_frac))
        if getattr(args, "stratify_dev", False) and n_dev < len(rest_authors):
            dir_cnt: dict[int, int] = {}
            tot_cnt: dict[int, int] = {}
            for e in examples:
                if e.author_id in fold_of and fold_of[e.author_id] != f:
                    tot_cnt[e.author_id] = tot_cnt.get(e.author_id, 0) + 1
                    if e.trend != 0:
                        dir_cnt[e.author_id] = dir_cnt.get(e.author_id, 0) + 1
            ordered = sorted(rest_authors, key=lambda a: (-dir_cnt.get(a, 0), -tot_cnt.get(a, 0)))
            m = len(ordered)
            dev_authors = [rng.choice(ordered[round(j * m / n_dev) : max(round(j * m / n_dev) + 1, round((j + 1) * m / n_dev))])
                           for j in range(n_dev)]
            dev_set = set(dev_authors)
            train_authors = [a for a in rest_authors if a not in dev_set]
        else:
            dev_authors, train_authors = rest_authors[:n_dev], rest_authors[n_dev:]
    frac = getattr(args, "train_frac", None)
    if frac is not None and frac < 1.0:
        random.Random(seed * 1000 + f + 500_000).shuffle(train_authors)
        train_authors = train_authors[: max(1, round(len(train_authors) * frac))]
    return set(dev_authors), set(train_authors)


def cross_validate_count(examples: list[Example], args, seed: int) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    fold_of = author_folds(examples, args.folds, args.split_seed)
    X = np.asarray([activity_features(e) for e in examples])
    oof_t = np.zeros((len(examples), len(TREND_LABELS)), np.float32)
    oof_s = np.zeros((len(examples), len(STATE_LABELS)), np.float32)
    n_train = []
    for f in range(args.folds):
        if getattr(args, "train_frac", None) is not None:
            _, keep = split_authors(examples, fold_of, f, seed, args)
            tr = [i for i, e in enumerate(examples) if e.author_id in keep]
        else:
            tr = [i for i, e in enumerate(examples) if fold_of[e.author_id] != f]
        n_train.append(len(tr))
        te = [i for i, e in enumerate(examples) if fold_of[e.author_id] == f]
        sc = StandardScaler().fit(X[tr])
        for attr, oof, n in (("trend", oof_t, len(TREND_LABELS)), ("state", oof_s, len(STATE_LABELS))):
            y = np.asarray([getattr(examples[i], attr) for i in tr])
            clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed).fit(sc.transform(X[tr]), y)
            prob = np.zeros((len(te), n), np.float32)
            prob[:, clf.classes_] = clf.predict_proba(sc.transform(X[te]))
            oof[te] = prob
    return {"trend_prob": oof_t, "state_prob": oof_s, "best_epochs": [], "n_train": n_train}


_STAGE1_CACHE: dict[int, list[np.ndarray]] = {}


def fold_post_probs(examples: list[Example], fold_of: dict[int, int], f: int, args) -> list[np.ndarray]:
    """Stage-1 post probabilities for every period of outer fold f (cached; shared by heads and seeds)."""
    if f not in _STAGE1_CACHE and getattr(args, "post_probs_dir", ""):
        z = np.load(Path(args.post_probs_dir) / f"fold_{f}.npz")
        prob = dict(zip(z["post_id"].tolist(), z["prob"]))
        _STAGE1_CACHE[f] = [np.stack([prob[r] for r in e.post_ids]) for e in examples]
        print(f"  [stage1 fold={f}] loaded from {args.post_probs_dir}", flush=True)
    if f not in _STAGE1_CACHE:
        rest = [i for i, e in enumerate(examples) if fold_of[e.author_id] != f]
        test = [i for i, e in enumerate(examples) if fold_of[e.author_id] == f]
        rest_ex = [examples[i] for i in rest]
        out = [None] * len(examples)
        for i, p in zip(rest, post_state.crossfit(rest_ex, args.stage1["feats"], args.stage1_model, 4, 0, author_folds)):
            out[i] = p
        model = post_state.fit(rest_ex, args.stage1["feats"], args.stage1_model, 0)
        for i, p in zip(test, post_state.predict(model, [examples[i] for i in test], args.stage1["feats"])):
            out[i] = p
        _STAGE1_CACHE[f] = out
        print(f"  [stage1 fold={f}] done", flush=True)
    return _STAGE1_CACHE[f]


def augment_fold(examples: list[Example], fold_of: dict[int, int], f: int, args) -> list[Example]:
    """Append stage-1 post probabilities and/or previous-period context to every post vector."""
    probs = fold_post_probs(examples, fold_of, f, args)
    prev = args.stage1["prev"]
    out = []
    for i, e in enumerate(examples):
        parts = [e.emb]
        if args.post_probs:
            parts.append(probs[i].astype(np.float32))
        if args.prev_context:
            ctx = post_state.context_vector(examples, probs, prev, i)
            parts.append(np.broadcast_to(ctx, (len(e.emb), len(ctx))))
        out.append(dataclasses.replace(e, emb=np.concatenate(parts, axis=1)))
    return out


def cross_validate(examples: list[Example], args, head: str, device: torch.device, seed: int) -> dict:
    if head == "count":
        return cross_validate_count(examples, args, seed)
    fold_of = author_folds(examples, args.folds, args.split_seed)
    oof_t = np.zeros((len(examples), len(TREND_LABELS)), np.float32)
    oof_s = np.zeros((len(examples), len(STATE_LABELS)), np.float32)
    epochs, folds, n_train = [], [], []
    for f in range(args.folds):
        test_idx = [i for i, e in enumerate(examples) if fold_of[e.author_id] == f]
        dev_authors, train_authors = split_authors(examples, fold_of, f, seed, args)
        if getattr(args, "stage1", None) is not None:
            examples_f = augment_fold(examples, fold_of, f, args)
        else:
            examples_f = examples
        train = [e for e in examples_f if e.author_id in train_authors]
        dev = [e for e in examples_f if e.author_id in dev_authors]
        n_train.append(len(train))
        model, best_epoch, dev_score = train_one(train, dev, args, head, device, seed * 100 + f)
        pt, ps = predict(model, [examples_f[i] for i in test_idx], device, args.batch_size)
        oof_t[test_idx], oof_s[test_idx] = pt, ps
        dt, ds = predict(model, dev, device, args.batch_size)
        folds.append({"test_idx": test_idx, "dev_trend_prob": dt, "dev_state_prob": ds,
                      "dev_trend": np.asarray([e.trend for e in dev], dtype=np.int64),
                      "dev_state": np.asarray([e.state for e in dev], dtype=np.int64)})
        epochs.append(best_epoch)
        print(f"  [{head} seed={seed} fold={f}] train={len(train)} dev={len(dev)} test={len(test_idx)} "
              f"best_epoch={best_epoch} dev={dev_score:.3f}", flush=True)
    return {"trend_prob": oof_t, "state_prob": oof_s, "best_epochs": epochs, "folds": folds, "n_train": n_train}


# ---------------------------------------------------------------- post-hoc calibration

BIAS_GRID = np.round(np.linspace(-2.0, 3.0, 26), 2)


def fit_bias(prob: np.ndarray, y: np.ndarray, n: int, rounds: int = 2) -> np.ndarray:
    if len(y) == 0:
        return np.zeros(n)
    logp = np.log(np.clip(prob, 1e-9, 1.0))
    b = np.zeros(n)
    for _ in range(rounds):
        for c in range(1, n):
            best = (-1.0, 0.0, b[c])
            for v in BIAS_GRID:
                b[c] = v
                f = macro_f1(y, (logp + b).argmax(1), n)
                if (f, -abs(v)) > best[:2]:
                    best = (f, -abs(v), v)
            b[c] = best[2]
    return b


def _shift(prob: np.ndarray, bias: np.ndarray) -> np.ndarray:
    q = np.exp(np.log(np.clip(prob, 1e-9, 1)) + bias)
    return q / q.sum(1, keepdims=True)


def calibrate(cv: dict, n_t: int, n_s: int) -> dict:
    out_t, out_s = cv["trend_prob"].copy(), cv["state_prob"].copy()
    biases = []
    for fd in cv["folds"]:
        bt = fit_bias(fd["dev_trend_prob"], fd["dev_trend"], n_t)
        bs = fit_bias(fd["dev_state_prob"], fd["dev_state"], n_s)
        idx = fd["test_idx"]
        out_t[idx] = _shift(cv["trend_prob"][idx], bt)
        out_s[idx] = _shift(cv["state_prob"][idx], bs)
        biases.append({"trend": bt.tolist(), "state": bs.tolist()})
    return {"trend_prob": out_t, "state_prob": out_s, "best_epochs": cv["best_epochs"], "biases": biases}


def ensemble(cvs: list[dict]) -> dict:
    folds = []
    for parts in zip(*[c["folds"] for c in cvs]):
        assert all(p["test_idx"] == parts[0]["test_idx"] for p in parts)
        folds.append({"test_idx": parts[0]["test_idx"],
                      "dev_trend_prob": np.mean([p["dev_trend_prob"] for p in parts], 0),
                      "dev_state_prob": np.mean([p["dev_state_prob"] for p in parts], 0),
                      "dev_trend": parts[0]["dev_trend"], "dev_state": parts[0]["dev_state"]})
    return {"trend_prob": np.mean([c["trend_prob"] for c in cvs], 0),
            "state_prob": np.mean([c["state_prob"] for c in cvs], 0), "best_epochs": [], "folds": folds}


# ---------------------------------------------------------------- evaluation

def silver_metrics(examples: list[Example], pt: np.ndarray, ps: np.ndarray) -> dict:
    yt, ys = [e.trend for e in examples], [e.state for e in examples]
    per_t = f1_score(yt, pt, labels=list(range(len(TREND_LABELS))), average=None, zero_division=0)
    per_s = f1_score(ys, ps, labels=list(range(len(STATE_LABELS))), average=None, zero_division=0)
    return {
        "trend_macro_f1": macro_f1(yt, pt, len(TREND_LABELS)),
        "trend_acc": float(accuracy_score(yt, pt)),
        "state_macro_f1": macro_f1(ys, ps, len(STATE_LABELS)),
        "state_acc": float(accuracy_score(ys, ps)),
        "trend_f1_per_class": dict(zip(TREND_LABELS, map(float, per_t))),
        "state_f1_per_class": dict(zip(STATE_LABELS, map(float, per_s))),
    }


def agreement(pred: list[str], ref: list[str]) -> dict:
    if not ref:
        return {"n": 0}
    kappa = cohen_kappa_score(pred, ref) if len(set(pred) | set(ref)) > 1 else float("nan")
    return {"n": len(ref), "acc": float(accuracy_score(ref, pred)), "kappa": float(kappa)}


def expert_metrics(examples: list[Example], experts: dict[int, dict], pred_trend: list[str],
                   pred_state: list[str]) -> dict:
    rows = [(i, experts[e.record_id]) for i, e in enumerate(examples) if e.record_id in experts]
    out = {}
    for who in ("A", "B", "agree"):
        st_p, st_r, tr_p, tr_r = [], [], [], []
        for i, lab in rows:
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
                st_p.append(pred_state[i]); st_r.append(d)
            if t is not None and t != "UNCERTAIN":
                tr_p.append(pred_trend[i]); tr_r.append(t)
        out[who] = {"dominant": agreement(st_p, st_r), "trend": agreement(tr_p, tr_r)}
    return out


def summarize(values: list[float]) -> dict:
    a = np.asarray(values, dtype=float)
    ok = a[~np.isnan(a)]
    if ok.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "runs": [float(x) for x in a]}
    std = float(ok.std(ddof=1)) if ok.size > 1 else float("nan")
    return {"mean": float(ok.mean()), "std": std, "runs": [float(x) for x in a]}


def base_results(examples: list[Example], experts: dict[int, dict]) -> dict:
    silver_trend = [TREND_LABELS[e.trend] for e in examples]
    silver_state = [STATE_LABELS[e.state] for e in examples]
    major_t = max(set(silver_trend), key=silver_trend.count)
    major_s = max(set(silver_state), key=silver_state.count)
    return {
        "n_periods": len(examples),
        "n_authors": len({e.author_id for e in examples}),
        "reference": {
            "majority_class": silver_metrics(
                examples,
                np.full(len(examples), TREND_LABELS.index(major_t)),
                np.full(len(examples), STATE_LABELS.index(major_s)),
            ),
            "llm_vs_experts": expert_metrics(examples, experts, silver_trend, silver_state),
        },
        "heads": {},
    }


def write_results(examples: list[Example], experts: dict[int, dict], cvs: dict, seeds: int,
                  results: dict, out_dir: Path, t0: float) -> None:
    """Score every (variant, seed) run and write metrics.json, oof_predictions.csv and oof_probs.npz."""
    oof_rows, probs = [], {}
    variants = list(dict.fromkeys(h for h, _ in cvs))

    for head in variants:
        runs = []
        for seed in range(seeds):
            cv = cvs[(head, seed)]
            probs[f"{head}|{seed}|trend"], probs[f"{head}|{seed}|state"] = cv["trend_prob"], cv["state_prob"]
            pt, ps = cv["trend_prob"].argmax(1), cv["state_prob"].argmax(1)
            pred_t, pred_s = [TREND_LABELS[i] for i in pt], [STATE_LABELS[i] for i in ps]
            runs.append({
                "silver": silver_metrics(examples, pt, ps),
                "experts": expert_metrics(examples, experts, pred_t, pred_s),
                "best_epochs": cv["best_epochs"],
                **({"n_train": cv["n_train"]} if "n_train" in cv else {}),
                **({"biases": cv["biases"]} if "biases" in cv else {}),
            })
            for e, a_, b_ in zip(examples, pred_t, pred_s):
                oof_rows.append([head, seed, e.record_id, e.author_id, TREND_LABELS[e.trend], a_,
                                 STATE_LABELS[e.state], b_, int(e.record_id in experts)])
            s_ = runs[-1]["silver"]
            print(f"[{head} seed={seed}] silver trend F1={s_['trend_macro_f1']:.3f} "
                  f"state F1={s_['state_macro_f1']:.3f}", flush=True)
        agg = {k: summarize([r["silver"][k] for r in runs])
               for k in ("trend_macro_f1", "trend_acc", "state_macro_f1", "state_acc")}
        for who in ("A", "B", "agree"):
            for task in ("dominant", "trend"):
                for m in ("acc", "kappa"):
                    agg[f"expert_{who}_{task}_{m}"] = summarize(
                        [r["experts"][who][task].get(m, float("nan")) for r in runs])
                agg[f"expert_{who}_{task}_n"] = runs[0]["experts"][who][task]["n"]
        results["heads"][head] = {"summary": agg, "runs": runs}
    np.savez_compressed(out_dir / "oof_probs.npz", record_id=np.asarray([e.record_id for e in examples]), **probs)

    with open(out_dir / "oof_predictions.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["head", "seed", "record_id", "author_id", "trend_silver", "trend_pred",
                    "state_silver", "state_pred", "expert_reviewed"])
        w.writerows(oof_rows)
    results["elapsed_sec"] = round(time.time() - t0, 1)
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))

    print("\n=== summary (mean +/- std over seeds; silver = LLM labels, out-of-fold) ===")
    ref = results["reference"]["majority_class"]
    print(f"majority class      trend F1={ref['trend_macro_f1']:.3f}  state F1={ref['state_macro_f1']:.3f}")
    for head, r in results["heads"].items():
        s = r["summary"]

        def fmt(k: str, s: dict = s) -> str:
            return f"{s[k]['mean']:.3f}±{s[k]['std']:.3f}"
        print(f"{head:<16}    trend F1={fmt('trend_macro_f1')}  state F1={fmt('state_macro_f1')}  "
              f"| vs agree: trend k={fmt('expert_agree_trend_kappa')} "
              f"| vs A: trend k={fmt('expert_A_trend_kappa')} "
              f"| vs B: trend k={fmt('expert_B_trend_kappa')}")
    print(f"\noutputs: {out_dir}  ({results['elapsed_sec']}s)")


# ---------------------------------------------------------------- main

def pick_device(name: str, allow_mps: bool) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if allow_mps and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", default=str(REPO / "corpus.db"))
    p.add_argument("--expert-dir", default=str(DEFAULT_EXPERT), help="Argilla snapshot with records.json/users.json")
    p.add_argument("--encoder", default="sentence-transformers/all-mpnet-base-v2")
    p.add_argument("--max-length", type=int, default=384, help="encoder token limit per post")
    p.add_argument("--encode-batch-size", type=int, default=32)
    p.add_argument("--encode-device", default="auto", help="auto = cuda > mps > cpu")
    p.add_argument("--device", default="auto", help="training device; auto = cuda > cpu (MPS is non-deterministic)")
    p.add_argument("--head", nargs="+", default=["gru"], choices=HEADS + ("count",),
                   help="'count' = logistic regression on activity statistics only (no text)")
    p.add_argument("--no-time", action="store_true", help="zero the per-post time features (ablation)")
    p.add_argument("--circadian-time", action="store_true", help="append UTC+9 time-of-day sin/cos and window size")
    p.add_argument("--parent-chars", type=int, default=0, help="prepend replied-to parent snippet when encoding comments")
    p.add_argument("--embed-instruct", default="", help="instruction prefix for instruction-aware encoders ('clinical' or custom)")
    p.add_argument("--prev-emb", action="store_true", help="provide causal prior-window mean post embedding & gap")
    p.add_argument("--emb-dropout", type=float, default=0.0, help="dropout on frozen input post embeddings")
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--cw-mode", default="class", choices=("class", "sample"))
    p.add_argument("--cos-lr", action="store_true", help="use cosine annealing LR schedule over --epochs")
    p.add_argument("--stratify-dev", action="store_true", help="stratify dev authors by directional-period density")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--split-seed", type=int, default=0, help="fixes the author folds across runs")
    p.add_argument("--seeds", type=int, default=3, help="training repeats per head")
    p.add_argument("--dev-frac", type=float, default=0.15, help="share of training authors held out for early stopping")
    p.add_argument("--train-frac", type=float, default=None,
                   help="learning curve: keep this share of the training authors (dev and test folds unchanged)")
    p.add_argument("--max-posts", type=int, default=64)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--layers", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--state-weight", type=float, default=1.0, help="loss weight of dominant_state")
    p.add_argument("--select-on", default="mean", choices=("mean", "trend"),
                   help="dev score for early stopping: mean of trend and state macro-F1, or trend only")
    p.add_argument("--post-weight", type=float, default=0.0, help="auxiliary post-level loss weight (ablation)")
    p.add_argument("--cw-power", type=float, default=0.5, help="class weight = (inverse frequency) ** power")
    p.add_argument("--conf-power", type=float, default=0.0,
                   help="per-period loss weight = (LLM label confidence) ** power; 0 = off")
    p.add_argument("--post-probs", action="store_true",
                   help="append stage-1 post-state probabilities (cross-fitted) to every post vector")
    p.add_argument("--prev-context", action="store_true",
                   help="append the author's previous period summary (stage-1 probabilities) to every post vector")
    p.add_argument("--stage1-encoders", nargs="+", default=[post_state.DEFAULT_SPEC],
                   help="encoder specs name:pooling:max_length concatenated for the stage-1 classifier")
    p.add_argument("--stage1-model", default="lr", choices=("lr", "mlp"))
    p.add_argument("--post-probs-dir", default="",
                   help="use precomputed stage-1 probabilities (fold_<f>.npz with post_id, prob) instead")
    p.add_argument("--trend-mode", default="flat", choices=("flat", "factored"),
                   help="factored = P(any trend) x P(direction | trend) instead of one 4-way softmax")
    p.add_argument("--state-to-trend", action="store_true",
                   help="feed the predicted (detached) dominant-state distribution to the trend layer")
    p.add_argument("--mood-weight", type=float, default=0.0,
                   help="weight of the continuous mood auxiliary losses (post score, period shift and spread)")
    p.add_argument("--pooling", default="mean", choices=("mean", "cls", "eos"), help="post embedding pooling")
    p.add_argument("--calibrate", action="store_true",
                   help="also report '<head>+cal': per-fold class offsets fitted on the dev split")
    p.add_argument("--ensemble", nargs="*", default=[],
                   help="heads whose probabilities are averaged per seed into an extra 'ens' variant")
    p.add_argument("--limit", type=int, default=0, help="use only the first N periods (smoke test)")
    p.add_argument("--out", default="", help="output dir (default: runs/trend_model/<timestamp>)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    t0 = time.time()
    out_dir = Path(args.out) if args.out else OUT_ROOT / datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    periods = load_periods(args.db)
    if args.limit:
        periods = periods[: args.limit]
    texts, emb_tag = format_posts_for_embed(periods, args.parent_chars, args.embed_instruct)
    print(f"[data] {len(periods)} periods, {len({p.author_id for p in periods})} authors, {len(texts)} posts", flush=True)

    vecs = encode_posts(texts, args.encoder, OUT_ROOT / "emb_cache", pick_device(args.encode_device, True),
                        args.max_length, args.encode_batch_size, args.pooling, tag=emb_tag)
    examples = build_examples(periods, vecs, args.max_posts, circadian=args.circadian_time)
    if args.prev_emb:
        attach_prev_embeddings(examples)
    if args.no_time:
        for e in examples:
            e.tfeat[:] = 0.0
    experts = load_expert_labels(Path(args.expert_dir) / "records.json", Path(args.expert_dir) / "users.json")
    print(f"[data] expert-reviewed periods found in corpus: "
          f"{sum(e.record_id in experts for e in examples)}/{len(experts)}", flush=True)
    device = pick_device(args.device, False)
    print(f"[train] device={device}", flush=True)
    if (args.post_probs or args.prev_context) and args.train_frac is not None:
        raise SystemExit("--train-frac cannot be combined with --post-probs / --prev-context")
    args.stage1 = None
    if args.post_probs or args.prev_context:
        raw_texts = {p.reddit_id: p.text for per in periods for p in per.posts}
        args.stage1 = {"feats": None if args.post_probs_dir else
                       post_state.load_features(raw_texts, args.stage1_encoders, OUT_ROOT / "emb_cache",
                                                torch.device("cpu")),
                       "prev": post_state.previous_index(examples)}

    results = base_results(examples, experts)

    cvs = {}
    for head in args.head:
        for seed in range(args.seeds):
            cvs[(head, seed)] = cross_validate(examples, args, head, device, seed)
    if args.ensemble:
        assert set(args.ensemble) <= set(args.head), "--ensemble heads must also be in --head"
        assert "count" not in args.ensemble, "the count baseline has no dev predictions to ensemble"
        for seed in range(args.seeds):
            cvs[("ens", seed)] = ensemble([cvs[(h, seed)] for h in args.ensemble])
    if args.calibrate:
        for (head, seed) in list(cvs):
            if head != "count":
                cvs[(head + "+cal", seed)] = calibrate(cvs[(head, seed)], len(TREND_LABELS), len(STATE_LABELS))
    write_results(examples, experts, cvs, args.seeds, results, out_dir, t0)


if __name__ == "__main__":
    main()
