"""Stage-1 post-state classifier shared by the two-stage model and the temporal heads.

A classifier on frozen post vectors predicts the single-post LLM state of
every post. Periods used for training a downstream model get cross-fitted
probabilities (inner author folds), so the downstream model sees the same
kind of out-of-sample noise at training and at test time.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch import nn

from .data import POST_STATE_LABELS
from .encode import encode_posts

N_POST = len(POST_STATE_LABELS)
IGNORE = -100

# encoder spec "name:pooling:max_length"
DEFAULT_SPEC = "sentence-transformers/all-mpnet-base-v2:mean:384"


def load_features(texts: dict[str, str], specs: list[str], cache_dir: Path, device) -> dict[str, np.ndarray]:
    """Concatenate the (cached) vectors of several encoders per post id."""
    parts = []
    for spec in specs:
        name, pooling, max_length = spec.rsplit(":", 2)
        parts.append(encode_posts(texts, name, cache_dir, device, int(max_length), 16, pooling))
    return {rid: np.concatenate([p[rid] for p in parts]).astype(np.float32) for rid in texts}


class _MLP(nn.Module):
    def __init__(self, d: int, hidden: int = 256, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(0.1), nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, N_POST))

    def forward(self, x):
        return self.net(x)


class Stage1:
    """Logistic regression or a one-hidden-layer MLP with balanced class weights."""

    def __init__(self, kind: str = "lr", seed: int = 0):
        self.kind, self.seed = kind, seed

    def fit(self, X: np.ndarray, y: np.ndarray) -> Stage1:
        self.sc = StandardScaler().fit(X)
        Xs = self.sc.transform(X).astype(np.float32)
        if self.kind == "lr":
            self.clf = LogisticRegression(C=0.05, max_iter=2000, class_weight="balanced", random_state=self.seed)
            self.clf.fit(Xs, y)
            return self
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        counts = np.bincount(y, minlength=N_POST) + 1.0
        w = torch.tensor(counts.sum() / (N_POST * counts), dtype=torch.float32)
        self.clf = _MLP(Xs.shape[1])
        opt = torch.optim.AdamW(self.clf.parameters(), lr=1e-3, weight_decay=1e-2)
        ce = nn.CrossEntropyLoss(weight=w)
        Xt, yt = torch.from_numpy(Xs), torch.from_numpy(y.astype(np.int64))
        for _ in range(8):  # fixed budget; no inner dev split to keep stage 1 cheap
            self.clf.train()
            for idx in np.array_split(rng.permutation(len(Xs)), max(1, len(Xs) // 128)):
                loss = ce(self.clf(Xt[idx]), yt[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
        self.clf.eval()
        return self

    @torch.no_grad()
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xs = self.sc.transform(X).astype(np.float32)
        if self.kind == "lr":
            p = np.zeros((len(X), N_POST))
            p[:, self.clf.classes_] = self.clf.predict_proba(Xs)
            return p
        return self.clf(torch.from_numpy(Xs)).softmax(-1).numpy()


def _xy(examples, feats):
    X = np.concatenate([np.stack([feats[r] for r in e.post_ids]) for e in examples])
    y = np.concatenate([e.post_state for e in examples])
    keep = y != IGNORE
    return X[keep], y[keep]


def fit(examples, feats, kind: str, seed: int) -> Stage1:
    return Stage1(kind, seed).fit(*_xy(examples, feats))


def predict(model: Stage1, examples, feats) -> list[np.ndarray]:
    return [model.predict_proba(np.stack([feats[r] for r in e.post_ids])) for e in examples]


def crossfit(examples, feats, kind: str, k: int, seed: int, folds_fn) -> list[np.ndarray]:
    """Out-of-fold post probabilities over `examples`, folds by author (folds_fn = author_folds)."""
    fold_of = folds_fn(examples, k, seed + 1)
    out = [None] * len(examples)
    for f in range(k):
        tr = [e for e in examples if fold_of[e.author_id] != f]
        te = [i for i, e in enumerate(examples) if fold_of[e.author_id] == f]
        for i, p in zip(te, predict(fit(tr, feats, kind, seed), [examples[i] for i in te], feats)):
            out[i] = p
    return out


def previous_index(examples) -> list[int]:
    """Index of the same author's preceding period (by window start), or -1."""
    order = sorted(range(len(examples)), key=lambda i: (examples[i].author_id, examples[i].window_start))
    prev = [-1] * len(examples)
    for a, b in zip(order, order[1:]):
        if examples[a].author_id == examples[b].author_id:
            prev[b] = a
    return prev


def context_vector(examples, probs: list[np.ndarray], prev: list[int], i: int) -> np.ndarray:
    """Previous period summary: mean post-state probabilities, has-previous flag, log gap."""
    j = prev[i]
    if j < 0:
        return np.zeros(N_POST + 2, np.float32)
    gap_days = max(examples[i].window_start - examples[j].window_start, 0.0) / 86400
    return np.concatenate([probs[j].mean(0), [1.0, np.log1p(gap_days) / np.log1p(365)]]).astype(np.float32)
