"""Generative Chain-of-Thought SFT for 14-day period trend and state prediction.

Unlike ``finetune.py`` (which attaches linear heads to the last prompt token and runs a single
forward pass at test time), ``sft.py`` fine-tunes a causal chat/reasoning LLM with LoRA using its
native ``<think>...</think>`` template:

  1. Training: given clinical rules + chronological ``[Day d HH:MM | post]`` entries, the model
     generates concise clinical reasoning inside ``<think>...</think>`` (opposite-pole cues,
     discrete change points, trajectory summary) followed by JSON
     ``{"dominant_state": "...", "trend_direction": "..."}``.
     Loss combines ``think_weight * CE(think) + CE(answer_json)``, weighted per period by
     batch-size-invariant sample class weights so minority trends are not drowned out by NO_TREND.
  2. Inference: on held-out author folds, the model generates ``<think>...</think>`` via batched
     greedy decoding, and exact 5-class ``state`` and 4-class ``trend`` probabilities are scored
     over candidate JSON completions conditioned on the generated reasoning prefix (zero parse
     failures, full ``oof_probs.npz`` / ``oof_predictions.csv`` / ``metrics.json`` compatibility).
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import random
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

from .data import STATE_LABELS, TREND_LABELS, WINDOW_TZ, Period, _connect, load_expert_labels, load_periods
from .finetune import IGNORE, _aggregate, period_text
from .train import (
    DEFAULT_EXPERT,
    OUT_ROOT,
    author_folds,
    cache_key,
    expert_metrics,
    macro_f1,
    pick_device,
    sample_class_weights,
    silver_metrics,
    split_authors,
)

CACHE_FIELDS = ("model", "max_length", "max_post_chars", "think_tokens", "max_new_tokens", "epochs",
                "batch_size", "grad_accum", "lr", "think_weight", "state_weight", "cw_power",
                "grad_ckpt", "bf16", "lora_r", "lora_alpha", "lora_dropout", "dev_frac", "stratify_dev")

SYSTEM_PROMPT = (
    "You are an expert clinical longitudinal analyst assessing Reddit posts and comments written by "
    "one user with bipolar disorder during a 14-day period.\n\n"
    "### 1. dominant_state (primary mood state across the whole period)\n"
    "- MANIC: severe elevation, grandiosity, markedly decreased sleep with high drive, pressured/chaotic "
    "writing, reckless risk-taking, or mood-congruent psychosis/cosmic delusions.\n"
    "- HYPOMANIC: mild-to-moderate elevation, decreased need for sleep with retained function, late-night "
    "bursts, multi-project starts, oversharing, or retrospective accounts of recent hypomanic acts even "
    "if narrated with regret.\n"
    "- DEPRESSIVE: sadness, hopelessness, anhedonia, worthlessness, withdrawal, functional impairment. "
    "SAFETY OVERRIDE: ANY current suicidal or self-harm ideation defaults dominant_state to DEPRESSIVE, "
    "unless (a) embedded in grandiose/psychotic manic content, or (b) strictly past-tense recovery with "
    "positive/forward-looking closing posts and zero present death wish.\n"
    "- STABLE: euthymic everyday topics, proportional reactions, or sustained recovery framing.\n"
    "- UNCERTAIN: posts are too brief/off-topic for clinical reading, with NO suicidal cue and NO manic cue.\n"
    "Weight signals across the whole period rather than flipping dominant_state on a single mild outlier post.\n\n"
    "### 2. trend_direction (trajectory from early to late in the 14-day window, independent of dominant_state)\n"
    "- TOWARDS_DEPRESSION: progressive shift from stable/elevated toward depressive symptoms over the window. "
    "(If already depressed at the start and stays depressed throughout -> NO_TREND.)\n"
    "- TOWARDS_MANIA: progressive shift from stable/depressed toward hypomanic/manic symptoms, escalating pace, "
    "late-night activity, or sleep loss. (If already elevated at the start and stays elevated -> NO_TREND.)\n"
    "- FLUCTUATING: sequential switching between states across different days without a consistent endpoint "
    "direction. (Simultaneous opposite-pole cues in the same post/day = mixed features, NOT FLUCTUATING.)\n"
    "- NO_TREND: roughly the same state throughout, or single-post periods unless the post itself narrates "
    "a clear recent shift within the window.\n\n"
    "Think concisely inside <think>...</think> (list opposite-pole cues, discrete change points with Day and "
    "pre_state -> post_state, and a brief early-vs-late trajectory summary), then output ONLY a JSON object:\n"
    '{"dominant_state": "<STATE>", "trend_direction": "<TREND>"}'
)


@dataclass
class SFTExample:
    record_id: int
    author_id: int
    prompt_str: str
    think_body: str
    ans_json: str
    trend: int
    state: int


def build_sft_examples(db_path: str | Path, periods: list[Period], tok, max_post_chars: int,
                       max_length: int, timestamps: bool = True) -> list[SFTExample]:
    rows = dict(_connect(db_path).execute(
        f"SELECT id, llm_result FROM analysis_records WHERE id IN ({','.join(str(p.record_id) for p in periods)})"))
    # Reserve ~650 tokens for the system prompt and chat wrapper so `<think>\n` is never cut off.
    post_budget = max(1024, max_length - 650)
    out: list[SFTExample] = []
    for p in periods:
        r = json.loads(rows[p.record_id])
        opp = r.get("opposite_pole_symptoms") or []
        opp_str = "Opposite-pole cues: " + ("; ".join(" ".join(str(x).split()) for x in opp) if opp else "none")
        cps = []
        for cp in r.get("change_points") or []:
            try:
                ts = datetime.strptime(str(cp.get("date"))[:10], "%Y-%m-%d").replace(tzinfo=WINDOW_TZ).timestamp()
                day = f"Day {min(max(int((ts - p.window_start) // 86400) + 1, 1), 14)}: "
            except (ValueError, TypeError):
                day = ""
            ev = " ".join(str(cp.get("event") or "").split())
            cps.append(f"- {day}{cp.get('pre_state')} -> {cp.get('post_state')}. {ev}")
        cp_str = "Change points:\n" + "\n".join(cps) if cps else "Change points: none"
        sum_str = "Summary: " + " ".join(str(r.get("trend_summary") or "").split())
        think_body = f"{opp_str}\n{cp_str}\n{sum_str}"
        ans_json = json.dumps({"dominant_state": p.dominant, "trend_direction": p.trend})

        body_txt, _, _ = period_text(p, max_post_chars, post_budget, timestamps=timestamps)
        user_msg = f"14-day period ({len(p.posts)} {'post' if len(p.posts) == 1 else 'posts'}):\n{body_txt}"
        # Truncate user_msg if an extreme period still exceeds post_budget tokens, preserving chat tags.
        u_ids = tok(user_msg, add_special_tokens=False)["input_ids"]
        if len(u_ids) > post_budget:
            user_msg = tok.decode(u_ids[:post_budget], skip_special_tokens=True)
        prompt_str = tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg}],
            tokenize=False, add_generation_prompt=True, enable_thinking=True,
        )
        out.append(SFTExample(
            record_id=p.record_id,
            author_id=p.author_id,
            prompt_str=prompt_str,
            think_body=think_body,
            ans_json=ans_json,
            trend=TREND_LABELS.index(p.trend),
            state=STATE_LABELS.index(p.dominant),
        ))
    return out


def sft_batches(data: list[SFTExample], tok, bs: int, max_length: int, think_tokens: int,
                device: torch.device, shuffle_rng=None):
    idx = list(range(len(data)))
    if shuffle_rng is None:
        order = sorted(idx, key=lambda i: len(data[i].prompt_str))
        chunks = [order[i : i + bs] for i in range(0, len(order), bs)]
    else:
        shuffle_rng.shuffle(idx)
        pool, chunks = bs * 50, []
        for i in range(0, len(idx), pool):
            part = sorted(idx[i : i + pool], key=lambda j: len(data[j].prompt_str))
            chunks += [part[k : k + bs] for k in range(0, len(part), bs)]
        shuffle_rng.shuffle(chunks)

    close_ids = tok("\n</think>\n\n", add_special_tokens=False)["input_ids"]
    for c in chunks:
        seqs, labs, roles = [], [], []
        for i in c:
            ex = data[i]
            pr = tok(ex.prompt_str, add_special_tokens=False, truncation=True, max_length=max_length)["input_ids"]
            th = tok(ex.think_body, add_special_tokens=False, truncation=True, max_length=think_tokens)["input_ids"] + close_ids
            an = tok(ex.ans_json, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
            full = pr + th + an
            lp, lt, la = len(pr), len(th), len(an)
            lb = [IGNORE] * len(full)
            rl = [0] * len(full)  # 1 = think token target, 2 = answer JSON token target
            lb[lp - 1 : lp + lt - 1] = th
            rl[lp - 1 : lp + lt - 1] = [1] * lt
            lb[lp + lt - 1 : lp + lt + la - 1] = an
            rl[lp + lt - 1 : lp + lt + la - 1] = [2] * la
            seqs.append(full)
            labs.append(lb)
            roles.append(rl)
        width = -(-max(len(s) for s in seqs) // 128) * 128
        ids = torch.full((len(c), width), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(c), width), dtype=torch.long)
        lab = torch.full((len(c), width), IGNORE, dtype=torch.long)
        rol = torch.zeros((len(c), width), dtype=torch.long)
        for b, (s, l, r) in enumerate(zip(seqs, labs, roles)):
            ids[b, : len(s)] = torch.tensor(s, dtype=torch.long)
            att[b, : len(s)] = 1
            lab[b, : len(l)] = torch.tensor(l, dtype=torch.long)
            rol[b, : len(r)] = torch.tensor(r, dtype=torch.long)
        enc = {"input_ids": ids.to(device), "attention_mask": att.to(device),
               "lm_labels": lab.to(device), "role": rol.to(device)}
        y = {"trend": torch.tensor([data[i].trend for i in c], device=device),
             "state": torch.tensor([data[i].state for i in c], device=device)}
        yield c, enc, y


@torch.no_grad()
def _score_candidates(model, tok, stem_ids: list[int], suffixes: list[str], device: torch.device,
                      bf16: bool) -> np.ndarray:
    """Exact normalized probabilities across candidate suffixes appended to `stem_ids`."""
    suf_toks = [tok(s, add_special_tokens=False)["input_ids"] for s in suffixes]
    seqs = [stem_ids + st for st in suf_toks]
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), tok.pad_token_id, dtype=torch.long, device=device)
    att = torch.zeros((len(seqs), width), dtype=torch.long, device=device)
    for b, s in enumerate(seqs):
        ids[b, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        att[b, : len(s)] = 1
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
        logits = model(input_ids=ids, attention_mask=att, use_cache=False).logits
    # Slice only the positions around the stem boundary for fp32 log_softmax
    start = len(stem_ids) - 1
    logp = logits[:, start : width - 1, :].float().log_softmax(dim=-1)
    scores = np.zeros(len(suffixes), dtype=np.float64)
    for b, st in enumerate(suf_toks):
        scores[b] = sum(float(logp[b, j, tok_id].item()) for j, tok_id in enumerate(st))
    scores -= scores.max()
    probs = np.exp(scores)
    return (probs / probs.sum()).astype(np.float32)


@torch.no_grad()
def predict_sft(model, data: list[SFTExample], tok, args, device: torch.device,
                raw_file: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    pt = np.zeros((len(data), len(TREND_LABELS)), np.float32)
    ps = np.zeros((len(data), len(STATE_LABELS)), np.float32)
    if not data:
        return pt, ps

    # Sort by prompt length so left-padded generation batches waste minimal padding.
    order = sorted(range(len(data)), key=lambda i: len(data[i].prompt_str))
    gen_thinks = [""] * len(data)
    raw_texts = [""] * len(data)
    prev_side = tok.padding_side
    tok.padding_side = "left"
    bs = args.eval_batch_size
    for start in range(0, len(order), bs):
        chunk = order[start : start + bs]
        enc = tok([data[i].prompt_str for i in chunk], add_special_tokens=False,
                  padding=True, return_tensors="pt").to(device)
        in_width = enc["input_ids"].size(1)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16):
            gen = model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
                use_cache=True,
            )
        for b, idx in enumerate(chunk):
            new_ids = gen[b, in_width:]
            txt = tok.decode(new_ids, skip_special_tokens=True)
            raw_texts[idx] = txt
            gen_thinks[idx] = txt.split("</think>")[0].strip() if "</think>" in txt else txt.strip()
    tok.padding_side = prev_side

    # Score candidate JSON completions conditioned on each generated <think> prefix.
    for i, ex in enumerate(data):
        prefix = ex.prompt_str + gen_thinks[i] + "\n</think>\n\n"
        stem_s = tok(prefix + '{"dominant_state": "', add_special_tokens=False)["input_ids"]
        ps[i] = _score_candidates(model, tok, stem_s, [f'{s}"' for s in STATE_LABELS], device, args.bf16)
        s_hat = STATE_LABELS[int(ps[i].argmax())]
        stem_t = tok(prefix + f'{{"dominant_state": "{s_hat}", "trend_direction": "',
                     add_special_tokens=False)["input_ids"]
        pt[i] = _score_candidates(model, tok, stem_t, [f'{t}"}}' for t in TREND_LABELS], device, args.bf16)

    if raw_file is not None:
        raw_file.parent.mkdir(parents=True, exist_ok=True)
        with open(raw_file, "w") as fh:
            for i, ex in enumerate(data):
                fh.write(json.dumps({
                    "record_id": ex.record_id,
                    "gen": raw_texts[i],
                    "pred_state": STATE_LABELS[int(ps[i].argmax())],
                    "pred_trend": TREND_LABELS[int(pt[i].argmax())],
                }, ensure_ascii=False) + "\n")
    return pt, ps


def train_one_sft(train: list[SFTExample], dev: list[SFTExample], tok, args, device: torch.device, seed: int):
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(seed)
    rng = random.Random(seed)
    dtype = torch.bfloat16 if args.bf16 else torch.float32
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    model = get_peft_model(
        base,
        LoraConfig(
            task_type="CAUSAL_LM",
            target_modules="all-linear",
            bias="none",
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
        ),
    ).to(device)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    decay, no_decay = [], []
    trainable = set()
    for name, prm in model.named_parameters():
        if prm.requires_grad:
            trainable.add(name)
            (no_decay if prm.ndim < 2 or "norm" in name.lower() else decay).append(prm)
    n_train_p = sum(prm.numel() for _, prm in model.named_parameters() if prm.requires_grad)
    print(f"    trainable parameters: {n_train_p / 1e6:.1f}M", flush=True)

    opt = torch.optim.AdamW([
        {"params": decay, "lr": args.lr, "weight_decay": 0.01},
        {"params": no_decay, "lr": args.lr, "weight_decay": 0.0},
    ])
    n_batches = math.ceil(len(train) / args.batch_size)
    steps_per_epoch = math.ceil(n_batches / args.grad_accum)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps_per_epoch * args.epochs),
                                            steps_per_epoch * args.epochs)
    wt_t = sample_class_weights([e.trend for e in train], len(TREND_LABELS), args.cw_power).to(device)
    wt_s = sample_class_weights([e.state for e in train], len(STATE_LABELS), args.cw_power).to(device)

    best, best_score, best_epoch = None, -1.0, args.epochs
    for epoch in range(1, args.epochs + 1):
        model.train()
        t_ep = time.time()
        pending, cur_accum = 0, args.grad_accum
        th_sum, an_sum, n_seen = 0.0, 0.0, 0
        for step, (_, enc, y) in enumerate(sft_batches(train, tok, args.batch_size, args.max_length,
                                                       args.think_tokens, device, rng)):
            if pending == 0:
                cur_accum = min(args.grad_accum, n_batches - step)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16):
                logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                               use_cache=False).logits
                sel = enc["lm_labels"] != IGNORE
                sel_logits = logits[sel]
            tok_nll = nn.functional.cross_entropy(sel_logits.float(), enc["lm_labels"][sel], reduction="none")
            sel_roles = enc["role"][sel]

            per_b, off_b = [], 0
            for b_idx in range(enc["lm_labels"].size(0)):
                cnt = int((enc["lm_labels"][b_idx] != IGNORE).sum().item())
                if cnt <= 0:
                    continue
                b_nll = tok_nll[off_b : off_b + cnt]
                b_role = sel_roles[off_b : off_b + cnt]
                off_b += cnt
                m_th = b_nll[b_role == 1].mean() if (b_role == 1).any() else b_nll.sum() * 0.0
                m_an = b_nll[b_role == 2].mean() if (b_role == 2).any() else b_nll.sum() * 0.0
                th_sum += float(m_th.item())
                an_sum += float(m_an.item())
                n_seen += 1
                w_b = (wt_t[y["trend"][b_idx]] + args.state_weight * wt_s[y["state"][b_idx]]) / (1.0 + args.state_weight)
                per_b.append((args.think_weight * m_th + m_an) * w_b)

            loss = torch.stack(per_b).mean() / cur_accum
            loss.backward()
            pending += 1
            if step % 200 == 0:
                print(f"      step {step} ({time.time() - t_ep:.0f}s)", flush=True)
            if pending == cur_accum:
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad()
                pending = 0
        if pending:
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()

        mem = f", peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB" if device.type == "cuda" else ""
        stat = f"think_ce={th_sum / max(n_seen, 1):.3f} ans_ce={an_sum / max(n_seen, 1):.3f}"
        if dev:
            if args.grad_ckpt:
                model.gradient_checkpointing_disable()
            pt, ps = predict_sft(model, dev, tok, args, device)
            if args.grad_ckpt:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            f_t = macro_f1([e.trend for e in dev], pt.argmax(1), len(TREND_LABELS))
            f_s = macro_f1([e.state for e in dev], ps.argmax(1), len(STATE_LABELS))
            score = f_t if args.select_on == "trend" else 0.5 * (f_t + f_s)
            print(f"    epoch {epoch} dev={score:.3f} (trend {f_t:.3f} state {f_s:.3f}; {stat}; "
                  f"{time.time() - t_ep:.0f}s{mem})", flush=True)
            if score > best_score:
                best_score, best_epoch = score, epoch
                best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in trainable}
        else:
            print(f"    epoch {epoch} ({stat}; {time.time() - t_ep:.0f}s{mem})", flush=True)

    if args.grad_ckpt:
        model.gradient_checkpointing_disable()
    if dev and best is not None:
        model.load_state_dict(best, strict=False)
    else:
        best_score = float("nan")
    return model, best_epoch, best_score


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", default=str(Path(__file__).resolve().parents[2] / "corpus.db"))
    p.add_argument("--expert-dir", default=str(DEFAULT_EXPERT))
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--max-length", type=int, default=8192)
    p.add_argument("--max-post-chars", type=int, default=1500)
    p.add_argument("--think-tokens", type=int, default=320)
    p.add_argument("--max-new-tokens", type=int, default=384)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--dev-frac", type=float, default=0.0,
                   help="0 = train on 100%% of non-test authors for the full --epochs")
    p.add_argument("--stratify-dev", action="store_true")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--eval-batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--think-weight", type=float, default=0.5,
                   help="weight on <think> reasoning token CE relative to answer JSON token CE (1.0)")
    p.add_argument("--state-weight", type=float, default=0.3,
                   help="relative weight of state vs trend in per-period sample class weighting")
    p.add_argument("--cw-power", type=float, default=0.5)
    p.add_argument("--select-on", choices=("mean", "trend"), default="trend")
    p.add_argument("--no-timestamps", dest="timestamps", action="store_false")
    p.add_argument("--no-grad-ckpt", dest="grad_ckpt", action="store_false")
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--head-name", default="cot_sft")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--only-folds", type=int, nargs="*", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--raw-dir", default=str(Path.home() / "trend_model_raw" / "sft"),
                   help="directory outside the repository for generated reasoning traces (they quote posts)")
    args = p.parse_args(argv)

    t0 = time.time()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))
    raw_root = Path(args.raw_dir) / out_dir.name if args.raw_dir else None
    device = pick_device("auto", True)

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    periods = load_periods(args.db)
    if args.limit:
        periods = periods[: args.limit]
    data = build_sft_examples(args.db, periods, tok, args.max_post_chars, args.max_length,
                              timestamps=args.timestamps)
    experts = load_expert_labels(Path(args.expert_dir) / "records.json", Path(args.expert_dir) / "users.json")
    lens = [len(tok(e.prompt_str, add_special_tokens=False)["input_ids"]) for e in data]
    print(f"[sft data] {len(data)} periods, device={device}, prompt tokens mean={int(np.mean(lens))} "
          f"median={int(np.median(lens))} p90={int(np.percentile(lens, 90))} max={max(lens)}", flush=True)
    print(f"[sft target sample] think_chars={len(data[0].think_body)} ans={data[0].ans_json}", flush=True)

    fold_of = author_folds(data, args.folds, args.split_seed)
    runs, oof_rows, probs = {}, [], {}
    folds = args.only_folds if args.only_folds is not None else list(range(args.folds))
    for seed in range(args.seeds):
        oof_t = np.full((len(data), len(TREND_LABELS)), np.nan, np.float32)
        oof_s = np.full((len(data), len(STATE_LABELS)), np.nan, np.float32)
        fold_ntrain = []
        for f in folds:
            test_idx = [i for i, e in enumerate(data) if fold_of[e.author_id] == f]
            dev_authors, train_authors = split_authors(data, fold_of, f, seed, args)
            train = [e for e in data if e.author_id in train_authors]
            dev = [e for e in data if e.author_id in dev_authors]
            fold_ntrain.append(len(train))
            print(f"  [sft seed={seed} fold={f}] train={len(train)} dev={len(dev)} test={len(test_idx)}", flush=True)

            cache = out_dir / f"fold_s{seed}_f{f}.npz"
            test_ids = np.asarray([data[i].record_id for i in test_idx])
            key = cache_key(args, CACHE_FIELDS + ("timestamps",), [e.record_id for e in train],
                            [e.record_id for e in dev], test_ids, [seed])
            c = np.load(cache) if cache.exists() else None
            if c is not None and "key" in c and str(c["key"]) == key:
                pt, ps = c["pt"], c["ps"]
                best_epoch, dev_score = int(c["best_epoch"]), float(c["dev_score"])
                model = None
                print(f"  [sft seed={seed} fold={f}] loaded from {cache.name}", flush=True)
            else:
                model, best_epoch, dev_score = train_one_sft(train, dev, tok, args, device, seed * 100 + f)
                raw_f = raw_root / f"gen_s{seed}_f{f}.jsonl" if raw_root is not None else None
                t_pred = time.time()
                pt, ps = predict_sft(model, [data[i] for i in test_idx], tok, args, device, raw_file=raw_f)
                print(f"  [sft seed={seed} fold={f}] test inference done ({time.time() - t_pred:.0f}s)", flush=True)
                np.savez_compressed(cache, key=key, test_ids=test_ids, pt=pt, ps=ps,
                                    best_epoch=best_epoch, dev_score=dev_score)
            oof_t[test_idx], oof_s[test_idx] = pt, ps
            f_fold = macro_f1([data[i].trend for i in test_idx], pt.argmax(1), len(TREND_LABELS))
            print(f"  [sft seed={seed} fold={f}] best_epoch={best_epoch} test_fold_trend_F1={f_fold:.3f}", flush=True)
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        done = [i for i in range(len(data)) if not np.isnan(oof_t[i, 0])]
        sub = [data[i] for i in done]
        probs[f"{args.head_name}|{seed}|trend"] = oof_t
        probs[f"{args.head_name}|{seed}|state"] = oof_s
        pt, ps = oof_t[done].argmax(1), oof_s[done].argmax(1)
        pred_t, pred_s = [TREND_LABELS[i] for i in pt], [STATE_LABELS[i] for i in ps]
        runs.setdefault(args.head_name, []).append({
            "silver": silver_metrics(sub, pt, ps),
            "experts": expert_metrics(sub, experts, pred_t, pred_s),
            "n_scored": len(done),
            "n_train": fold_ntrain,
        })
        for e, a_, b_ in zip(sub, pred_t, pred_s):
            oof_rows.append([args.head_name, seed, e.record_id, e.author_id, TREND_LABELS[e.trend], a_,
                             STATE_LABELS[e.state], b_, int(e.record_id in experts)])
        s_ = runs[args.head_name][-1]["silver"]
        ex_ = runs[args.head_name][-1]["experts"]
        print(f"[{args.head_name} seed={seed}] silver trend F1={s_['trend_macro_f1']:.3f} "
              f"state F1={s_['state_macro_f1']:.3f} | doctor kappa agree={ex_['agree']['trend'].get('kappa', float('nan')):.2f} "
              f"A={ex_['A']['trend'].get('kappa', float('nan')):.2f} B={ex_['B']['trend'].get('kappa', float('nan')):.2f}",
              flush=True)

    result = {"heads": {name: {"summary": _aggregate(rs), "runs": rs} for name, rs in runs.items()},
              "elapsed_sec": round(time.time() - t0, 1)}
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
