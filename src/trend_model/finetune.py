"""Fine-tune a long-context model on the whole 14-day period.

All posts of a period are concatenated in time order with a day marker, e.g.

    [Day 1 | post] <title> <body>
    [Day 3 | comment] <body>

and a pretrained long-context encoder (ModernBERT by default) is fine-tuned
end-to-end with two classification heads (trend_direction, dominant_state).
Evaluation reuses the author-grouped cross-validation of ``train.py`` so the
two model families are scored on identical folds.

With --lora-r > 0 the backbone is frozen and LoRA adapters are trained instead,
which makes decoder LLMs (e.g. Qwen3-8B) usable as the backbone; use them with
--pooling last (the last non-padding token sees the whole period) and --bf16.
Only the trainable weights are kept in memory for the best epoch. LoRA needs
the ``peft`` package.

Example:
    python -m src.trend_model.finetune --seeds 1 --max-length 1024
    uv run --with peft python -m src.trend_model.finetune --model Qwen/Qwen3-8B --lora-r 16 \
        --pooling last --bf16 --max-length 8192 --batch-size 1 --grad-accum 8 --lr 1e-4 --epochs 5 \
        --head-name llm_lora
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import random
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

from .data import POST_STATE_LABELS, STATE_LABELS, TREND_LABELS, WINDOW_TZ, Period, load_expert_labels, load_periods
from .train import (
    DEFAULT_EXPERT,
    OUT_ROOT,
    author_folds,
    cache_key,
    calibrate,
    class_weights,
    expert_metrics,
    macro_f1,
    pick_device,
    sample_class_weights,
    silver_metrics,
    split_authors,
    summarize,
)

# Settings that change a fold's trained model (cache_key).
CACHE_FIELDS = ("model", "max_length", "max_post_chars", "epochs", "batch_size", "grad_accum", "lr", "head_lr",
                "state_weight", "cw_power", "grad_ckpt", "pooling", "bf16", "lora_r", "lora_alpha", "lora_dropout")
# Later options with their legacy defaults; they enter the key whenever changed from legacy behavior.
OPTIONAL_CACHE_FIELDS = {"contrast": False, "select_on": "mean", "instruction": False, "edge_weight": 0.0, "post_weight": 0.0,
                         "rationale_weight": 0.0, "rationale_tokens": 256, "rationale_order": "label_first",
                         "cw_mode": "legacy", "timestamps": False, "stratify_dev": False, "dev_frac": 0.15,
                         "parent_chars": 0, "prev_posts": 0, "label_smoothing": 0.0}
IGNORE = -100  # target value skipped by the auxiliary losses

# Task description put around the period text with --instruction, so a decoder LLM can use what it
# already knows about the labels (summarised from the trend part of the labelling prompt).
INSTRUCTION = (
    "Below are all Reddit posts and comments one user with bipolar disorder wrote during a 14-day period, "
    "in time order. Decide the direction of the user's mood over the period:\n"
    "- TOWARDS_DEPRESSION: the user moves from a stable or elevated state towards depression "
    "(hopelessness, anhedonia, self-criticism, withdrawal, shorter or rarer posts).\n"
    "- TOWARDS_MANIA: the user moves from a stable or depressed state towards hypomania or mania "
    "(less sleep, grandiose plans, racing thoughts, late-night or more frequent/chaotic posts).\n"
    "- FLUCTUATING: the state switches back and forth sequentially at different times without a consistent direction.\n"
    "- NO_TREND: the user stays in roughly the same state throughout (including staying depressed or staying elevated, "
    "or a single-post period without narrated recent change).\n"
    "Compare the early posts with the late posts.\n\nPosts:\n"
)
INSTRUCTION_END = "\n\nDirection of mood over this period:"
INSTRUCTION_END_REASON = "\n\nClinical reasoning and direction of mood over this period:"


@dataclass
class TextExample:
    record_id: int
    author_id: int
    text: str
    trend: int
    state: int
    late_start: int = -1  # character offset of the first post of the later half; -1 = fewer than two posts
    start: int = IGNORE  # state at the start / end of the period (auxiliary targets, see edge_states)
    end: int = IGNORE
    post_spans: list[tuple[int, int]] = field(default_factory=list)  # character span of each post in text
    post_states: list[int] = field(default_factory=list)  # single-post silver state of each post, or IGNORE
    rationale: str = ""  # teacher's answer and reasoning, generated after the prompt (--rationale-weight)


def edge_states(db_path, periods: list[Period]) -> dict[int, tuple[int, int]]:
    """Start and end state of each period, for the auxiliary heads of --edge-weight.

    Taken from the change points of the period's pseudo-label: the state before
    the first change point and after the last one. A NO_TREND period without
    change points starts and ends in its dominant state. Other periods without
    usable change points get IGNORE (no auxiliary loss).
    """
    from .data import _connect
    rows = dict(_connect(db_path).execute(
        f"SELECT id, llm_result FROM analysis_records WHERE id IN ({','.join(str(p.record_id) for p in periods)})"))
    out = {}
    for p in periods:
        cps = json.loads(rows[p.record_id]).get("change_points") or []
        s, e = (cps[0].get("pre_state"), cps[-1].get("post_state")) if cps else (None, None)
        if s in STATE_LABELS and e in STATE_LABELS:
            out[p.record_id] = (STATE_LABELS.index(s), STATE_LABELS.index(e))
        elif not cps and p.trend == "NO_TREND":
            out[p.record_id] = (STATE_LABELS.index(p.dominant),) * 2
        else:
            out[p.record_id] = (IGNORE, IGNORE)
    return out


def rationales(db_path, periods: list[Period], order: str = "label_first") -> dict[int, str]:
    """Text the model learns to generate after the prompt with --rationale-weight.

    Built from the pseudo-label: trend, dominant state, the change points (as day numbers of the
    window, like the day markers in the prompt) and the teacher's free-text summary. With
    order="label_first" the labels come first, so the hidden state the classification heads read
    is also the one that has to produce the label token; "reason_first" puts them last.
    """
    from .data import _connect
    rows = dict(_connect(db_path).execute(
        f"SELECT id, llm_result FROM analysis_records WHERE id IN ({','.join(str(p.record_id) for p in periods)})"))
    out = {}
    for p in periods:
        r = json.loads(rows[p.record_id])
        cps = []
        for cp in r.get("change_points") or []:
            try:
                ts = datetime.strptime(str(cp.get("date"))[:10], "%Y-%m-%d").replace(tzinfo=WINDOW_TZ).timestamp()
                day = f"Day {min(max(int((ts - p.window_start) // 86400) + 1, 1), 14)}: "
            except (ValueError, TypeError):
                day = ""
            cps.append(f"- {day}{cp.get('pre_state')} -> {cp.get('post_state')}. {' '.join(str(cp.get('event') or '').split())}")
        labels = f" {p.trend}\nDominant state: {p.dominant}"
        reason = ("Change points:\n" + "\n".join(cps) if cps else "Change points: none") \
            + "\nSummary: " + " ".join(str(r.get("trend_summary") or "").split())
        out[p.record_id] = labels + "\n" + reason if order == "label_first" else " " + reason + "\nDirection:" + labels
    return out


def build_prev_periods(periods: list[Period]) -> dict[int, Period | None]:
    """Map each period record_id to the same author's immediately preceding non-empty period."""
    by_author: dict[int, list[Period]] = {}
    for p in periods:
        by_author.setdefault(p.author_id, []).append(p)
    out: dict[int, Period | None] = {}
    for _, seq in by_author.items():
        seq.sort(key=lambda x: (x.window_start, x.record_id))
        for j, cur in enumerate(seq):
            out[cur.record_id] = seq[j - 1] if j > 0 else None
    return out


def build_instruction(parent_chars: int = 0, prev_posts: int = 0) -> str:
    if parent_chars <= 0 and prev_posts <= 0:
        return INSTRUCTION
    base = (
        "Below are all Reddit posts and comments one user with bipolar disorder wrote during a 14-day period, "
        "in time order. Decide the direction of the user's mood over the period:\n"
        "- TOWARDS_DEPRESSION: the user moves from a stable or elevated state towards depression "
        "(hopelessness, anhedonia, self-criticism, withdrawal, shorter or rarer posts).\n"
        "- TOWARDS_MANIA: the user moves from a stable or depressed state towards hypomania or mania "
        "(less sleep, grandiose plans, racing thoughts, late-night or more frequent/chaotic posts).\n"
        "- FLUCTUATING: the state switches back and forth sequentially at different times without a consistent direction.\n"
        "- NO_TREND: the user stays in roughly the same state throughout (including staying depressed or staying elevated, "
        "or a single-post period without narrated recent change).\n"
        "Compare the early posts with the late posts."
    )
    if parent_chars > 0:
        base += (
            "\nIn '[... | comment -> other: \"...\"] <reply>', the quoted snippet is another person's post "
            "for context only; judge ONLY this user's own reply."
        )
    if prev_posts > 0:
        base += (
            "\nUse 'Prior baseline' only to see the user's state entering Day 1; judge mood state and trend "
            "direction strictly over Days 1-14 (if a shift happened before Day 1 and the user stays in that "
            "state throughout Days 1-14, output NO_TREND).\n\n"
        )
    else:
        base += "\n\nPosts:\n"
    return base


def period_text(period: Period, max_post_chars: int, max_length: int,
                timestamps: bool = True, parent_chars: int = 0,
                prev_period: Period | None = None, prev_posts: int = 0) -> tuple[str, int, list[tuple[int, int]]]:
    """Concatenate posts with day (and HH:MM time-of-day) markers counted from the window start.

    Optionally includes truncated parent snippets on comment replies (`parent_chars > 0`) and
    causal closing posts from the author's preceding period (`prev_posts > 0`).
    """
    eff_tokens = max(1024, max_length - (320 if prev_posts > 0 else 0))
    cap = min(max_post_chars, max(150, int(eff_tokens * 3.5 / len(period.posts))))
    parts = []
    for p in period.posts:
        day = min(max(int((p.created_utc - period.window_start) // 86400) + 1, 1), 14)
        hm = f" {datetime.fromtimestamp(p.created_utc, WINDOW_TZ).strftime('%H:%M')}" if timestamps else ""
        if p.is_submission:
            header = f"[Day {day}{hm} | post]"
            body_cap = cap
        elif parent_chars > 0 and p.parent_text:
            p_cap = min(parent_chars, max(60, cap // 3))
            ptxt = " ".join(p.parent_text.split()).replace('"', "'")[:p_cap]
            who = "self" if p.parent_by_self else "other"
            header = f'[Day {day}{hm} | comment -> {who}: "{ptxt}"]'
            body_cap = max(120, cap - len(ptxt))
        else:
            header = f"[Day {day}{hm} | comment]"
            body_cap = cap
        body = " ".join(p.text.split())[:body_cap]
        parts.append(f"{header} {body}")
    n = len(parts)
    late_start = sum(len(s) + 1 for s in parts[: n // 2]) if n >= 2 else -1
    spans, pos = [], 0
    for s in parts:
        spans.append((pos, pos + len(s)))
        pos += len(s) + 1
    cur_text = "\n".join(parts)

    if prev_posts > 0:
        if prev_period is not None and prev_period.posts:
            tail = prev_period.posts[-prev_posts:]
            per_prev_cap = min(300, max(120, 900 // len(tail)))
            plines = []
            for q in tail:
                d_ago = max(1, round((period.window_start - q.created_utc) / 86400))
                q_hm = f" {datetime.fromtimestamp(q.created_utc, WINDOW_TZ).strftime('%H:%M')}" if timestamps else ""
                q_kind = "post" if q.is_submission else "comment"
                q_body = " ".join(q.text.split())[:per_prev_cap]
                plines.append(f"[Prior -{d_ago}d{q_hm} | {q_kind}] {q_body}")
            prefix = ("Prior baseline (user's closing posts before Day 1, for baseline reference only):\n"
                      + "\n".join(plines) + "\n\nCurrent 14-day period posts:\n")
        else:
            prefix = "Prior baseline: none (first observed window for this user).\n\nCurrent 14-day period posts:\n"
        if late_start >= 0:
            late_start += len(prefix)
        spans = [(a + len(prefix), b + len(prefix)) for a, b in spans]
        cur_text = prefix + cur_text
    return cur_text, late_start, spans


class PeriodClassifier(nn.Module):
    """Backbone + two linear heads (trend_direction, dominant_state).

    pooling: "mean" over non-padding tokens (encoders) or "last" non-padding token
    (decoders, whose last position attends to the whole period). The heads stay in
    fp32 when the backbone runs in bf16.

    contrast: the trend head also gets the difference between the mean hidden
    state of the later half of the posts and that of the earlier half, so the
    direction of change is an explicit input. The difference is zero for
    periods with a single post (or whose later half was truncated away).

    edges: two auxiliary heads on the pooled vector predict the state at the
    start and at the end of the period, so that vector has to encode where the
    user came from and where they ended up (the trend head reads the same vector).

    posts: an auxiliary head on the mean hidden state of each post's tokens
    predicts that post's single-post silver state, so the backbone learns
    where in the period the state changes. Used in training only.
    """

    def __init__(self, model_name: str, dropout: float = 0.1, pooling: str = "mean", bf16: bool = False,
                 lora: dict | None = None, contrast: bool = False, edges: bool = False, posts: bool = False,
                 lm: bool = False):
        super().__init__()
        dtype = torch.bfloat16 if bf16 else torch.float32
        self.lm_head = None
        if lm:  # rationale generation needs the (frozen) output embedding of a decoder
            full = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
            base, self.lm_head = full.model, full.lm_head
            for prm in self.lm_head.parameters():
                prm.requires_grad_(False)
        else:
            base = AutoModel.from_pretrained(model_name, dtype=dtype)
        # Multimodal checkpoints (e.g. Qwen3.5) wrap the text model; keep only that part.
        self.encoder = getattr(base, "language_model", base)
        h = self.encoder.config.hidden_size
        if lora:
            from peft import LoraConfig, get_peft_model
            self.encoder = get_peft_model(self.encoder, LoraConfig(target_modules="all-linear", bias="none", **lora))
        self.pooling = pooling
        self.contrast = contrast
        self.dropout = nn.Dropout(dropout)
        self.trend_out = nn.Linear(2 * h if contrast else h, len(TREND_LABELS))
        self.state_out = nn.Linear(h, len(STATE_LABELS))
        self.edges = edges
        if edges:
            self.start_out = nn.Linear(h, len(STATE_LABELS))
            self.end_out = nn.Linear(h, len(STATE_LABELS))
        self.posts = posts
        if posts:
            self.post_out = nn.Linear(h, len(POST_STATE_LABELS))

    @staticmethod
    def _mean(hidden, mask):
        m = mask.unsqueeze(-1).float()
        return (hidden.float() * m).sum(1) / m.sum(1).clamp(min=1.0)

    def forward(self, input_ids, attention_mask, late_mask=None, tok_post=None, prompt_len=None):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if self.pooling == "last":  # right padding: last real token is at length - 1
            # With a rationale appended, pool at the last prompt token; causal attention makes that
            # state identical to the one seen at inference, where nothing follows the prompt.
            last = (attention_mask.sum(1) if prompt_len is None else prompt_len) - 1
            pooled = hidden[torch.arange(hidden.size(0), device=hidden.device), last]
        else:
            pooled = self._mean(hidden, attention_mask)
        with torch.autocast(pooled.device.type, enabled=False):  # heads and loss in fp32
            pooled = self.dropout(pooled.float())
            trend_in = pooled
            if self.contrast:
                early_mask = attention_mask.bool() & ~late_mask
                both = (late_mask.any(1) & early_mask.any(1)).unsqueeze(-1).float()
                diff = (self._mean(hidden, late_mask) - self._mean(hidden, early_mask)) * both
                trend_in = torch.cat([pooled, self.dropout(diff)], dim=-1)
            out = {"trend": self.trend_out(trend_in), "state": self.state_out(pooled)}
            if prompt_len is not None:
                out["hidden"] = hidden
            if self.edges:
                out["start"], out["end"] = self.start_out(pooled), self.end_out(pooled)
            if self.posts and tok_post is not None:
                # Mean hidden state per post: tokens of post j carry index j, others -1 (sent to a spare slot).
                n_post = int(tok_post.max().item()) + 1 if tok_post.numel() else 0
                n_post = max(n_post, 1)
                slot = torch.where(tok_post >= 0, tok_post, n_post)
                hf = hidden.float()
                sums = hf.new_zeros(hf.size(0), n_post + 1, hf.size(-1))
                sums.scatter_add_(1, slot.unsqueeze(-1).expand(-1, -1, hf.size(-1)), hf)
                counts = hf.new_zeros(hf.size(0), n_post + 1).scatter_add_(1, slot, torch.ones_like(slot, dtype=hf.dtype))
                vec = sums[:, :n_post] / counts[:, :n_post].clamp(min=1.0).unsqueeze(-1)
                out["post"] = self.post_out(self.dropout(vec))
                out["post_count"] = counts[:, :n_post]
            return out


def batches(data: list[TextExample], tok, bs: int, max_length: int, device, shuffle_rng=None,
            contrast: bool = False, posts: bool = False, rationale_tokens: int = 0):
    """Length-bucketed batches.

    For training, indices are shuffled, grouped into pools of 50 batches,
    sorted by length inside each pool and then chunked, so batch membership
    changes every epoch while padding stays small. With contrast, the encoding
    also carries "late_mask": the tokens of the later half of the posts. With
    posts, it carries "tok_post" (index of the post each token belongs to, -1
    for none) and the targets carry "post" (per-post states, padded with IGNORE).
    """
    if shuffle_rng is None:
        order = sorted(range(len(data)), key=lambda i: len(data[i].text))
        chunks = [order[i : i + bs] for i in range(0, len(order), bs)]
    else:
        idx = list(range(len(data)))
        shuffle_rng.shuffle(idx)
        pool, chunks = bs * 50, []
        for i in range(0, len(idx), pool):
            part = sorted(idx[i : i + pool], key=lambda j: len(data[j].text))
            chunks += [part[k : k + bs] for k in range(0, len(part), bs)]
        shuffle_rng.shuffle(chunks)
    for idx in chunks if rationale_tokens else []:
        # Prompt (truncated as usual) followed by the rationale and EOS; "lm_labels" holds the token
        # to predict at each position (IGNORE outside the rationale), "prompt_len" the pooling position.
        pr = [tok(data[i].text, truncation=True, max_length=max_length)["input_ids"] for i in idx]
        ra = [tok(data[i].rationale, add_special_tokens=False, truncation=True, max_length=rationale_tokens)["input_ids"]
              + [tok.eos_token_id] for i in idx]
        width = -(-max(len(a) + len(b) for a, b in zip(pr, ra)) // 128) * 128
        ids = torch.full((len(idx), width), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(idx), width), dtype=torch.long)
        lab = torch.full((len(idx), width), IGNORE, dtype=torch.long)
        for b, (a, r) in enumerate(zip(pr, ra)):
            ids[b, : len(a) + len(r)] = torch.tensor(a + r)
            att[b, : len(a) + len(r)] = 1
            lab[b, len(a) - 1 : len(a) + len(r) - 1] = torch.tensor(r)  # position t predicts token t + 1
        enc = {"input_ids": ids, "attention_mask": att, "lm_labels": lab,
               "prompt_len": torch.tensor([len(a) for a in pr])}
        targets = {k: torch.tensor([getattr(data[i], k) for i in idx], device=device)
                   for k in ("trend", "state", "start", "end")}
        yield idx, {k: v.to(device) for k, v in enc.items()}, targets
    for idx in [] if rationale_tokens else chunks:
        # Pad to a multiple of 128 so the MPS allocator sees few distinct shapes
        # (its cache otherwise grows with every new sequence length).
        enc = tok([data[i].text for i in idx], padding=True, truncation=True, max_length=max_length,
                  pad_to_multiple_of=128, return_tensors="pt", return_offsets_mapping=contrast or posts)
        off = enc.pop("offset_mapping", None)  # [B, T, 2]; special and padding tokens have (0, 0)
        if contrast:
            start = torch.tensor([data[i].late_start for i in idx]).unsqueeze(1)
            enc["late_mask"] = (start >= 0) & (off[..., 0] >= start) & (off[..., 1] > off[..., 0]) \
                & enc["attention_mask"].bool()
        targets = {k: torch.tensor([getattr(data[i], k) for i in idx], device=device)
                   for k in ("trend", "state", "start", "end")}
        if posts:
            real = (off[..., 1] > off[..., 0]) & enc["attention_mask"].bool()
            tok_post = torch.full(real.shape, -1, dtype=torch.long)
            n_max = max(len(data[i].post_spans) for i in idx)
            post_y = torch.full((len(idx), max(n_max, 1)), IGNORE, dtype=torch.long)
            for b, i in enumerate(idx):
                spans = data[i].post_spans
                if not spans:
                    continue
                sp = torch.tensor(spans)  # [P, 2]
                inside = (off[b, None, :, 0] >= sp[:, None, 0]) & (off[b, None, :, 1] <= sp[:, None, 1]) & real[b]
                hit = inside.any(0)
                tok_post[b, hit] = inside[:, hit].float().argmax(0)
                post_y[b, : len(spans)] = torch.tensor(data[i].post_states)
            enc["tok_post"] = tok_post
            targets["post"] = post_y.to(device)
        yield idx, {k: v.to(device) for k, v in enc.items()}, targets


@torch.no_grad()
def predict(model, data, tok, args, device):
    model.eval()
    pt = np.zeros((len(data), len(TREND_LABELS)), np.float32)
    ps = np.zeros((len(data), len(STATE_LABELS)), np.float32)
    for idx, enc, _ in batches(data, tok, args.eval_batch_size, args.max_length, device, contrast=args.contrast):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16):
            out = model(enc["input_ids"], enc["attention_mask"], enc.get("late_mask"))
        pt[idx] = out["trend"].float().softmax(-1).cpu().numpy()
        ps[idx] = out["state"].float().softmax(-1).cpu().numpy()
    return pt, ps


def train_one(train, dev, tok, args, device, seed, test=None, history_path=None):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    lora = ({"r": args.lora_r, "lora_alpha": args.lora_alpha, "lora_dropout": args.lora_dropout}
            if args.lora_r > 0 else None)
    edges = args.edge_weight > 0
    posts = args.post_weight > 0
    rat = args.rationale_weight > 0
    model = PeriodClassifier(args.model, pooling=args.pooling, bf16=args.bf16, lora=lora,
                             contrast=args.contrast, edges=edges, posts=posts, lm=rat).to(device)
    if args.grad_ckpt:
        # Trades compute for memory; needed to fit 1,024-token periods on a 20 GB MPS budget.
        model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if lora:
            model.encoder.enable_input_require_grads()
    heads = [model.trend_out, model.state_out] + ([model.start_out, model.end_out] if edges else []) \
        + ([model.post_out] if posts else [])
    head_params = [prm for h in heads for prm in h.parameters()]
    decay, no_decay = [], []
    for name, prm in model.encoder.named_parameters():
        if prm.requires_grad:
            (no_decay if prm.ndim < 2 or "norm" in name.lower() else decay).append(prm)
    trainable = {n for n, prm in model.named_parameters() if prm.requires_grad}
    n_train_p = sum(prm.numel() for n, prm in model.named_parameters() if n in trainable)
    print(f"    trainable parameters: {n_train_p / 1e6:.1f}M", flush=True)
    opt = torch.optim.AdamW([
        {"params": decay, "lr": args.lr, "weight_decay": 0.01},
        {"params": no_decay, "lr": args.lr, "weight_decay": 0.0},
        {"params": head_params, "lr": args.head_lr, "weight_decay": 0.01},
    ])
    n_batches = math.ceil(len(train) / args.batch_size)
    steps_per_epoch = math.ceil(n_batches / args.grad_accum)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps_per_epoch * args.epochs),
                                            steps_per_epoch * args.epochs)
    use_sample_cw = args.cw_mode == "sample"
    wt_t = sample_class_weights([e.trend for e in train], len(TREND_LABELS), args.cw_power).to(device)
    wt_s = sample_class_weights([e.state for e in train], len(STATE_LABELS), args.cw_power).to(device)
    if not use_sample_cw:
        ce_t = nn.CrossEntropyLoss(weight=class_weights([e.trend for e in train], len(TREND_LABELS), args.cw_power).to(device))
        ce_s = nn.CrossEntropyLoss(weight=class_weights([e.state for e in train], len(STATE_LABELS), args.cw_power).to(device))
    if edges:
        edge_y = [y for e in train for y in (e.start, e.end) if y != IGNORE]
        wt_e = sample_class_weights(edge_y, len(STATE_LABELS), args.cw_power).to(device)
        ce_e = nn.CrossEntropyLoss(weight=class_weights(edge_y, len(STATE_LABELS), args.cw_power).to(device),
                                   ignore_index=IGNORE, reduction="sum")
    if posts:
        post_y = [y for e in train for y in e.post_states if y != IGNORE]
        wt_p = sample_class_weights(post_y, len(POST_STATE_LABELS), args.cw_power).to(device)
        ce_p = nn.CrossEntropyLoss(weight=class_weights(post_y, len(POST_STATE_LABELS), args.cw_power).to(device),
                                   ignore_index=IGNORE, reduction="sum")

    def sample_ce(logits, target, wt):
        return (nn.functional.cross_entropy(logits, target, reduction="none",
                                            label_smoothing=args.label_smoothing) * wt[target]).mean()

    def sample_masked_sum(logits, target, wt):
        keep = target != IGNORE
        if not keep.any():
            return logits.sum() * 0.0
        return (nn.functional.cross_entropy(logits[keep], target[keep], reduction="none") * wt[target[keep]]).sum()

    best, best_score, best_epoch = None, -1.0, args.epochs
    history = {"dev_pt": [], "dev_ps": [], "test_pt": [], "test_ps": []}
    for epoch in range(1, args.epochs + 1):
        model.train()
        t_ep = time.time()
        pending, cur_accum = 0, args.grad_accum
        lm_sum, lm_n = 0.0, 0
        for step, (_, enc, y) in enumerate(batches(train, tok, args.batch_size, args.max_length, device, rng,
                                                   contrast=args.contrast, posts=posts,
                                                   rationale_tokens=args.rationale_tokens if rat else 0)):
            if pending == 0:
                cur_accum = min(args.grad_accum, n_batches - step)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16):
                out = model(enc["input_ids"], enc["attention_mask"], enc.get("late_mask"), enc.get("tok_post"),
                            enc.get("prompt_len"))
                if rat:  # logits only at the rationale positions
                    sel = enc["lm_labels"] != IGNORE
                    lm_logits = model.lm_head(out["hidden"][sel])
            if use_sample_cw:
                loss = sample_ce(out["trend"], y["trend"], wt_t) + args.state_weight * sample_ce(out["state"], y["state"], wt_s)
            else:
                loss = ce_t(out["trend"], y["trend"]) + args.state_weight * ce_s(out["state"], y["state"])
            if rat:
                tok_nll = nn.functional.cross_entropy(lm_logits.float(), enc["lm_labels"][sel], reduction="none")
                if use_sample_cw:
                    per_b, raw_b, off_b = [], [], 0
                    for b_idx in range(enc["lm_labels"].size(0)):
                        cnt = int((enc["lm_labels"][b_idx] != IGNORE).sum().item())
                        if cnt > 0:
                            m_b = tok_nll[off_b : off_b + cnt].mean()
                            raw_b.append(m_b)
                            per_b.append(m_b * wt_t[y["trend"][b_idx]])
                            off_b += cnt
                    lm_loss_raw = torch.stack(raw_b).mean()
                    lm_loss = torch.stack(per_b).mean()
                else:
                    lm_loss = lm_loss_raw = tok_nll.mean()
                loss = loss + args.rationale_weight * lm_loss
                lm_sum, lm_n = lm_sum + lm_loss_raw.item(), lm_n + 1
            if edges:  # summed and divided by the batch size, so batches without edge targets add 0, not NaN
                n = 2 * len(y["start"])
                if use_sample_cw:
                    loss = loss + args.edge_weight * (sample_masked_sum(out["start"], y["start"], wt_e)
                                                      + sample_masked_sum(out["end"], y["end"], wt_e)) / n
                else:
                    loss = loss + args.edge_weight * (ce_e(out["start"], y["start"]) + ce_e(out["end"], y["end"])) / n
            if posts:  # mean over the labelled posts that survived truncation
                n_post = out["post"].size(1)
                py = y["post"][:, :n_post]
                py = torch.where(out["post_count"][:, : py.size(1)] > 0, py, IGNORE)
                n_lab = int((py != IGNORE).sum())
                if n_lab:
                    flat_out = out["post"][:, : py.size(1)].reshape(-1, len(POST_STATE_LABELS))
                    flat_y = py.reshape(-1)
                    if use_sample_cw:
                        loss = loss + args.post_weight * sample_masked_sum(flat_out, flat_y, wt_p) / n_lab
                    else:
                        loss = loss + args.post_weight * ce_p(flat_out, flat_y) / n_lab
            loss = loss / cur_accum
            loss.backward()
            pending += 1
            if device.type == "mps" and step % 25 == 0:
                torch.mps.empty_cache()
            if step % 200 == 0:
                print(f"      step {step} ({time.time() - t_ep:.0f}s)", flush=True)
            if pending == cur_accum:
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad()
                pending = 0
        if pending:  # safety fallback
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
        mem = f", peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB" if device.type == "cuda" else ""
        if lm_n:
            mem += f", rationale loss {lm_sum / lm_n:.3f}"
        if dev:
            pt, ps = predict(model, dev, tok, args, device)
            f_t = macro_f1([e.trend for e in dev], pt.argmax(1), len(TREND_LABELS))
            f_s = macro_f1([e.state for e in dev], ps.argmax(1), len(STATE_LABELS))
            score = f_t if args.select_on == "trend" else 0.5 * (f_t + f_s)
            print(f"    epoch {epoch} dev={score:.3f} (trend {f_t:.3f} state {f_s:.3f}; {time.time() - t_ep:.0f}s{mem})",
                  flush=True)
            if score > best_score:
                best_score, best_epoch = score, epoch
                best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in trainable}
        else:
            pt = np.zeros((0, len(TREND_LABELS)), np.float32)
            ps = np.zeros((0, len(STATE_LABELS)), np.float32)
            print(f"    epoch {epoch} ({time.time() - t_ep:.0f}s{mem})", flush=True)
        if history_path is not None:
            tt, ts = predict(model, test, tok, args, device)
            for k, v in (("dev_pt", pt), ("dev_ps", ps), ("test_pt", tt), ("test_ps", ts)):
                history[k].append(v)
            np.savez_compressed(history_path, dev_ids=[e.record_id for e in dev],
                                test_ids=[e.record_id for e in test], **{k: np.stack(v) for k, v in history.items()})
    if dev and best is not None:
        model.load_state_dict(best, strict=False)
    else:
        best_score = float("nan")
    return model, best_epoch, best_score


def _aggregate(runs):
    agg = {k: summarize([r["silver"][k] for r in runs]) for k in ("trend_macro_f1", "trend_acc", "state_macro_f1", "state_acc")}
    for who in ("A", "B", "agree"):
        for task in ("dominant", "trend"):
            for m in ("acc", "kappa"):
                agg[f"expert_{who}_{task}_{m}"] = summarize([r["experts"][who][task].get(m, float("nan")) for r in runs])
            agg[f"expert_{who}_{task}_n"] = runs[0]["experts"][who][task]["n"]
    return agg


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", default=str(Path(__file__).resolve().parents[2] / "corpus.db"))
    p.add_argument("--expert-dir", default=str(DEFAULT_EXPERT))
    p.add_argument("--model", default="answerdotai/ModernBERT-base")
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--max-post-chars", type=int, default=1500, help="per-post character cap before concatenation")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--dev-frac", type=float, default=0.15,
                   help="0 = train on all non-test authors for the full --epochs without early stopping")
    p.add_argument("--stratify-dev", action="store_true",
                   help="stratify dev author selection by directional-period density when --dev-frac > 0")
    p.add_argument("--train-frac", type=float, default=None,
                   help="learning curve: keep this share of the training authors (dev and test folds unchanged)")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--epoch-history", action="store_true",
                   help="also predict the test fold after every epoch and save dev/test probabilities per epoch")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--eval-batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--state-weight", type=float, default=1.0)
    p.add_argument("--cw-power", type=float, default=0.5)
    p.add_argument("--cw-mode", choices=("sample", "legacy"), default="sample",
                   help="sample = batch-size-invariant per-sample class weights (fixes bs=1 cancellation)")
    p.add_argument("--label-smoothing", type=float, default=0.0,
                   help="label smoothing for main trend/state cross-entropy (prevents late-epoch logit saturation)")
    p.add_argument("--parent-chars", type=int, default=0,
                   help="> 0: include up to this many characters of parent post/comment context on replies")
    p.add_argument("--prev-posts", type=int, default=0,
                   help="> 0: prepend up to this many closing posts from the author's preceding period")
    p.add_argument("--no-timestamps", dest="timestamps", action="store_false",
                   help="omit HH:MM time-of-day from [Day d HH:MM | post] headers")
    p.add_argument("--device", default="auto", help="auto = cuda > mps > cpu")
    p.add_argument("--no-grad-ckpt", dest="grad_ckpt", action="store_false", help="disable gradient checkpointing")
    p.add_argument("--pooling", choices=("mean", "last"), default="mean", help="last = last non-padding token (decoders)")
    p.add_argument("--bf16", action="store_true", help="load the backbone in bf16 and autocast (heads stay fp32)")
    p.add_argument("--lora-r", type=int, default=0, help="> 0: freeze the backbone and train LoRA adapters of this rank")
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--contrast", action="store_true",
                   help="feed the trend head the later-half minus earlier-half mean hidden state as well")
    p.add_argument("--select-on", choices=("mean", "trend"), default="mean",
                   help="dev score for picking the best epoch: mean of both tasks' macro-F1, or trend only")
    p.add_argument("--instruction", action="store_true",
                   help="wrap the period text in a description of the trend labels (for decoder LLMs)")
    p.add_argument("--edge-weight", type=float, default=0.0,
                   help="> 0: add heads for the state at the start / end of the period (from the silver change "
                        "points) with this loss weight")
    p.add_argument("--post-weight", type=float, default=0.0,
                   help="> 0: add a head on each post's mean hidden state that predicts the post's single-post "
                        "silver state, with this loss weight (training only)")
    p.add_argument("--rationale-weight", type=float, default=0.0,
                   help="> 0: also train the decoder to generate the teacher's answer and reasoning after the "
                        "prompt, with this loss weight (training only; needs --pooling last and --instruction)")
    p.add_argument("--rationale-tokens", type=int, default=256, help="token cap of the generated rationale")
    p.add_argument("--rationale-order", choices=("label_first", "reason_first"), default="label_first")
    p.add_argument("--head-name", default="finetune", help="name of the model in metrics.json / oof_predictions.csv")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--only-folds", type=int, nargs="*", default=None, help="run a subset of folds (timing checks)")
    p.add_argument("--out", default="")
    args = p.parse_args(argv)

    t0 = time.time()
    out_dir = Path(args.out) if args.out else OUT_ROOT / ("ft-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))
    device = pick_device(args.device, True)

    all_periods = load_periods(args.db)
    prev_of = build_prev_periods(all_periods) if args.prev_posts > 0 else {}
    periods = all_periods[: args.limit] if args.limit else all_periods
    data = [TextExample(p.record_id, p.author_id, text, TREND_LABELS.index(p.trend), STATE_LABELS.index(p.dominant),
                        late_start, post_spans=spans,
                        post_states=[POST_STATE_LABELS.index(q.post_state) if q.post_state else IGNORE
                                     for q in p.posts])
            for p in periods for text, late_start, spans in [period_text(
                p, args.max_post_chars, args.max_length, timestamps=args.timestamps,
                parent_chars=args.parent_chars, prev_period=prev_of.get(p.record_id), prev_posts=args.prev_posts)]]
    if args.post_weight > 0:
        n_posts = sum(len(e.post_states) for e in data)
        n_lab = sum(y != IGNORE for e in data for y in e.post_states)
        print(f"[posts] {n_lab} of {n_posts} posts have a single-post state", flush=True)
    if args.edge_weight > 0:
        edge = edge_states(args.db, periods)
        for e in data:
            e.start, e.end = edge[e.record_id]
        print(f"[edges] start/end targets for {sum(e.start != IGNORE for e in data)} of {len(data)} periods "
              f"({sum(e.start != e.end for e in data if e.start != IGNORE)} with a change)", flush=True)
    if args.rationale_weight > 0:
        if args.pooling != "last" or not args.instruction or args.contrast or args.post_weight > 0:
            raise SystemExit("--rationale-weight needs --pooling last and --instruction, without --contrast / --post-weight")
        rat = rationales(args.db, periods, args.rationale_order)
        for e in data:
            e.rationale = rat[e.record_id]
        print(f"[rationale] example:\n{data[0].rationale}", flush=True)
    if args.instruction:
        inst_prefix = build_instruction(args.parent_chars, args.prev_posts)
        end_tag = (INSTRUCTION_END_REASON if args.rationale_weight > 0 and args.rationale_order == "reason_first"
                   else INSTRUCTION_END)
        for e in data:
            e.text = inst_prefix + e.text + end_tag
            if e.late_start >= 0:
                e.late_start += len(inst_prefix)
            e.post_spans = [(a + len(inst_prefix), b + len(inst_prefix)) for a, b in e.post_spans]
    experts = load_expert_labels(Path(args.expert_dir) / "records.json", Path(args.expert_dir) / "users.json")
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "right"  # last-token pooling assumes right padding
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    lens = [len(tok(e.text)["input_ids"]) for e in data]
    print(f"[data] {len(data)} periods, device={device}, tokens mean={int(np.mean(lens))} "
          f"median={int(np.median(lens))} p90={int(np.percentile(lens, 90))} p99={int(np.percentile(lens, 99))} "
          f"max={max(lens)} >{args.max_length}: {sum(l > args.max_length for l in lens)}", flush=True)

    fold_of = author_folds(data, args.folds, args.split_seed)
    runs, oof_rows, probs = {}, [], {}
    folds = args.only_folds if args.only_folds is not None else list(range(args.folds))
    for seed in range(args.seeds):
        oof_t = np.full((len(data), len(TREND_LABELS)), np.nan, np.float32)
        oof_s = np.full((len(data), len(STATE_LABELS)), np.nan, np.float32)
        fold_dev, fold_ntrain = [], []
        for f in folds:
            test_idx = [i for i, e in enumerate(data) if fold_of[e.author_id] == f]
            dev_authors, train_authors = split_authors(data, fold_of, f, seed, args)
            train = [e for e in data if e.author_id in train_authors]
            dev = [e for e in data if e.author_id in dev_authors]
            fold_ntrain.append(len(train))
            print(f"  [seed={seed} fold={f}] train={len(train)} dev={len(dev)} test={len(test_idx)}", flush=True)
            # Per-fold cache: a run that dies part-way resumes from the finished folds. The key
            # covers the training settings and the train/dev/test periods, so a cache written
            # with other settings is never reused.
            cache = out_dir / f"fold_s{seed}_f{f}.npz"
            test_ids = np.asarray([data[i].record_id for i in test_idx])
            fields = CACHE_FIELDS + tuple(k for k, d in OPTIONAL_CACHE_FIELDS.items() if getattr(args, k) != d)
            key = cache_key(args, fields, [e.record_id for e in train], [e.record_id for e in dev], test_ids,
                            [seed])
            c = np.load(cache) if cache.exists() else None
            if c is not None and "key" in c and str(c["key"]) == key:
                pt, ps, dt, ds = c["pt"], c["ps"], c["dt"], c["ds"]
                best_epoch, dev_score = int(c["best_epoch"]), float(c["dev_score"])
                model = None
                print(f"  [seed={seed} fold={f}] loaded from {cache.name}", flush=True)
            else:
                hist = out_dir / f"epochs_s{seed}_f{f}.npz" if args.epoch_history else None
                model, best_epoch, dev_score = train_one(train, dev, tok, args, device, seed * 100 + f,
                                                         test=[data[i] for i in test_idx], history_path=hist)
                pt, ps = predict(model, [data[i] for i in test_idx], tok, args, device)
                if dev:
                    dt, ds = predict(model, dev, tok, args, device)
                else:
                    dt = np.zeros((0, len(TREND_LABELS)), np.float32)
                    ds = np.zeros((0, len(STATE_LABELS)), np.float32)
                np.savez_compressed(cache, key=key, test_ids=test_ids, pt=pt, ps=ps, dt=dt, ds=ds,
                                    best_epoch=best_epoch, dev_score=dev_score)
            oof_t[test_idx], oof_s[test_idx] = pt, ps
            fold_dev.append({"test_idx": test_idx, "dev_trend_prob": dt, "dev_state_prob": ds,
                             "dev_trend": np.asarray([e.trend for e in dev]),
                             "dev_state": np.asarray([e.state for e in dev])})
            print(f"  [seed={seed} fold={f}] best_epoch={best_epoch} dev={dev_score:.3f}", flush=True)
            del model
            gc.collect()
            if device.type == "mps":
                torch.mps.empty_cache()
        done = [i for i in range(len(data)) if not np.isnan(oof_t[i, 0])]
        sub = [data[i] for i in done]
        variants = {args.head_name: (oof_t, oof_s)}
        if args.dev_frac > 0 and all(len(fd["dev_trend"]) > 0 for fd in fold_dev):
            cal = calibrate({"trend_prob": np.nan_to_num(oof_t, nan=1.0), "state_prob": np.nan_to_num(oof_s, nan=1.0),
                             "best_epochs": [], "folds": fold_dev}, len(TREND_LABELS), len(STATE_LABELS))
            variants[args.head_name + "+cal"] = (cal["trend_prob"], cal["state_prob"])
        for name, (vt, vs) in variants.items():
            probs[f"{name}|{seed}|trend"], probs[f"{name}|{seed}|state"] = vt, vs
            pt, ps = vt[done].argmax(1), vs[done].argmax(1)
            pred_t, pred_s = [TREND_LABELS[i] for i in pt], [STATE_LABELS[i] for i in ps]
            runs.setdefault(name, []).append({"silver": silver_metrics(sub, pt, ps),
                                              "experts": expert_metrics(sub, experts, pred_t, pred_s),
                                              "n_scored": len(done), "n_train": fold_ntrain})
            for e, a_, b_ in zip(sub, pred_t, pred_s):
                oof_rows.append([name, seed, e.record_id, e.author_id, TREND_LABELS[e.trend], a_,
                                 STATE_LABELS[e.state], b_, int(e.record_id in experts)])
            s_ = runs[name][-1]["silver"]
            print(f"[{name} seed={seed}] silver trend F1={s_['trend_macro_f1']:.3f} "
                  f"state F1={s_['state_macro_f1']:.3f}", flush=True)

    result = {"heads": {}}
    for name, rs in runs.items():
        result["heads"][name] = {"summary": _aggregate(rs), "runs": rs}
    result["elapsed_sec"] = round(time.time() - t0, 1)
    np.savez_compressed(out_dir / "oof_probs.npz", record_id=np.asarray([e.record_id for e in data]), **probs)
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    with open(out_dir / "oof_predictions.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["head", "seed", "record_id", "author_id", "trend_silver", "trend_pred",
                    "state_silver", "state_pred", "expert_reviewed"])
        w.writerows(oof_rows)
    print(f"outputs: {out_dir} ({result['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
