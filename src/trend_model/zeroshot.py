"""Zero-shot period labels from a small local LLM, with and without thinking.

The model gets the labelling prompt of the pseudo-labels (prompts/trend_analysis.md)
as the system message and one period as the user message, in the JSON layout the
labeller used. Posts are capped with the same per-post budget as finetune.py
(--max-length tokens), so the model sees as much text as the fine-tuned models.
Every period is labelled (no training, so no folds); the predictions are written
in the oof_predictions.csv layout of finetune.py for direct comparison.

Raw generations quote the posts, so they are written to --raw-dir (outside the
repository), not next to the predictions.

Needs vLLM; run it in its own environment, e.g.
    uv run --no-project --with vllm python -u -m src.trend_model.zeroshot \
        --model Qwen/Qwen3-4B --thinking --out runs/trend_model/zeroshot_qwen3_4b_think
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from sklearn.metrics import f1_score

from .data import STATE_LABELS, TREND_LABELS, Period, load_periods

ROOT = Path(__file__).resolve().parents[2]
TREND_RE = re.compile(r'"trend_direction"\s*:\s*"([A-Z_]+)"')
STATE_RE = re.compile(r'"dominant_state"\s*:\s*"([A-Z_]+)"')


def system_prompt() -> str:
    text = (ROOT / "prompts" / "trend_analysis.md").read_text()
    if text.startswith("---"):
        text = text.split("---", 2)[2]  # drop the front matter
    return text.strip()


def period_message(period: Period, max_post_chars: int, max_length: int) -> str:
    """One period in the labeller's input layout, posts capped as in finetune.period_text."""
    cap = min(max_post_chars, max(150, int(max_length * 3.5 / len(period.posts))))
    posts = []
    for p in period.posts:
        dt = datetime.fromtimestamp(p.created_utc, timezone.utc).strftime("%Y-%m-%d %H:%M")
        posts.append({"id": p.reddit_id, "dt": dt, "type": "post" if p.is_submission else "comment",
                      "txt": " ".join(p.text.split())[:cap]})
    items = [{"id": f"P{period.record_id}", "period_data": posts}]
    return json.dumps(items, ensure_ascii=False, separators=(",", ":"))


def parse(answer: str) -> tuple[str | None, str | None]:
    t, s = TREND_RE.search(answer), STATE_RE.search(answer)
    t = t.group(1) if t and t.group(1) in TREND_LABELS else None
    s = s.group(1) if s and s.group(1) in STATE_LABELS else None
    return t, s


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", default=str(ROOT / "corpus.db"))
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--thinking", action="store_true")
    p.add_argument("--max-length", type=int, default=8192, help="post budget in tokens, as in finetune.py")
    p.add_argument("--max-post-chars", type=int, default=1500)
    p.add_argument("--max-new-tokens", type=int, default=0, help="0 = 16384 with thinking, 2048 without")
    p.add_argument("--max-model-len", type=int, default=40960)
    p.add_argument("--gpu-mem", type=float, default=0.85, help="vLLM gpu_memory_utilization")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--head-name", default="")
    p.add_argument("--out", required=True)
    p.add_argument("--raw-dir", default=str(Path.home() / "trend_model_raw" / "zeroshot"))
    args = p.parse_args(argv)

    from vllm import LLM, SamplingParams  # imported late so --help works without vLLM

    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    head = args.head_name or ("zs_think" if args.thinking else "zs_nothink")

    periods = load_periods(args.db)
    if args.limit:
        periods = periods[: args.limit]
    sys_msg = system_prompt()

    llm = LLM(model=args.model, max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_mem,
              enable_prefix_caching=True, seed=args.seed)
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template([{"role": "system", "content": sys_msg},
                                        {"role": "user", "content": period_message(q, args.max_post_chars,
                                                                                   args.max_length)}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=args.thinking)
               for q in periods]
    lens = sorted(len(tok(x)["input_ids"]) for x in prompts)
    print(f"[data] {len(periods)} periods, prompt tokens median={lens[len(lens) // 2]} max={lens[-1]}", flush=True)

    # Sampling settings recommended by Qwen for each mode (greedy decoding loops in thinking mode).
    if args.thinking:
        sp = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, seed=args.seed,
                            max_tokens=args.max_new_tokens or 16384)
    else:
        sp = SamplingParams(temperature=0.7, top_p=0.8, top_k=20, seed=args.seed,
                            max_tokens=args.max_new_tokens or 2048)
    t1 = time.time()
    outs = llm.generate(prompts, sp)
    gen_s = time.time() - t1

    rows, fails, think_tok, out_tok, cut = [], Counter(), [], [], 0
    with open(raw_dir / f"{out.name}.jsonl", "w") as raw:
        for q, o in zip(periods, outs):
            c = o.outputs[0]
            text = c.text
            if c.finish_reason == "length":
                cut += 1
            answer = text.split("</think>")[-1] if "</think>" in text else ("" if args.thinking else text)
            if args.thinking and "</think>" in text:
                think_tok.append(len(tok(text.split("</think>")[0])["input_ids"]))
            out_tok.append(len(c.token_ids))
            t, s = parse(answer)
            if t is None:
                fails["trend"] += 1
            if s is None:
                fails["state"] += 1
            # Unparsable outputs count as wrong: the most frequent class would flatter the model.
            rows.append({"head": head, "seed": args.seed, "record_id": q.record_id, "author_id": q.author_id,
                         "trend_silver": q.trend, "trend_pred": t or "PARSE_FAIL",
                         "state_silver": q.dominant, "state_pred": s or "PARSE_FAIL", "expert_reviewed": 0})
            raw.write(json.dumps({"record_id": q.record_id, "finish": c.finish_reason, "text": text},
                                 ensure_ascii=False) + "\n")

    with open(out / "oof_predictions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    yt, pt = [r["trend_silver"] for r in rows], [r["trend_pred"] for r in rows]
    ys, ps = [r["state_silver"] for r in rows], [r["state_pred"] for r in rows]
    tf = f1_score(yt, pt, labels=TREND_LABELS, average="macro", zero_division=0)
    tc = f1_score(yt, pt, labels=TREND_LABELS, average=None, zero_division=0)
    sf = f1_score(ys, ps, labels=STATE_LABELS, average="macro", zero_division=0)
    mean = lambda v: sum(v) / len(v) if v else 0.0
    metrics = {"head": head, "n": len(rows), "trend_macro_f1": tf, "trend_per_class": dict(zip(TREND_LABELS, tc)),
               "state_macro_f1": sf, "parse_fail": dict(fails), "cut_by_length": cut,
               "mean_output_tokens": mean(out_tok), "mean_thinking_tokens": mean(think_tok),
               "generate_seconds": gen_s, "total_seconds": time.time() - t0}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"[{head}] trend F1={tf:.3f} {dict(zip(TREND_LABELS, tc.round(2)))} state F1={sf:.3f} "
          f"parse_fail={dict(fails)} cut={cut} out_tok={mean(out_tok):.0f} think_tok={mean(think_tok):.0f} "
          f"gen={gen_s:.0f}s", flush=True)


if __name__ == "__main__":
    main()
