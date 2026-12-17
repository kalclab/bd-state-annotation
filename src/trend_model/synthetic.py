"""Build a small, fully synthetic corpus database in the layout ``data.load_periods`` reads.

The real corpus is not released. This file documents the expected SQLite layout and
gives the training scripts something to run on; the texts are template sentences, so
the scores of a model trained on it mean nothing.

Example:
    python -m src.trend_model.synthetic --out runs/synthetic.db
    python -m src.trend_model.train --db runs/synthetic.db --head count mean gru --seeds 1 --out runs/trend_model/smoke
"""
from __future__ import annotations

import argparse
import json
import random
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .data import PERIOD_PROMPT, PERIOD_STRATEGY, POST_PROMPT, POST_STRATEGY, WINDOW_TZ

SCHEMA = """
CREATE TABLE authors (id INTEGER PRIMARY KEY, verification_status TEXT);
CREATE TABLE submissions (reddit_id TEXT PRIMARY KEY, author_id INTEGER, title TEXT, selftext TEXT,
                          created_utc REAL, is_deleted INTEGER DEFAULT 0);
CREATE TABLE comments (reddit_id TEXT PRIMARY KEY, author_id INTEGER, body TEXT, created_utc REAL,
                       submission_id TEXT, parent_id TEXT, is_deleted INTEGER DEFAULT 0);
-- One row per LLM annotation: a 14-day period (strategy 'period_14d_trend') or a single post ('single').
-- llm_result holds the JSON returned by the prompt; time_window_start is naive local time (UTC+9).
CREATE TABLE analysis_records (id INTEGER PRIMARY KEY, author_id INTEGER, strategy TEXT, prompt_version TEXT,
                               is_outdated INTEGER DEFAULT 0, llm_result TEXT, time_window_start TEXT);
-- Posts covered by an annotation; target_type is 'post' for submissions and 'comment' for comments.
CREATE TABLE analysis_targets (analysis_id INTEGER, reddit_id TEXT, target_type TEXT);
"""

TEXTS = {
    "STABLE": ["Routine week, work was fine and I slept normally.", "Thanks for sharing, that matches my experience."],
    "DEPRESSIVE": ["I could not get out of bed and nothing feels worth doing.", "Everything is heavy and I feel hopeless."],
    "HYPOMANIC": ["So much energy, I started three projects and barely need sleep.", "Ideas keep coming, I feel great."],
    "MANIC": ["I have not slept in days and I am sure this plan will change everything.", "Spent it all, no regrets."],
    "UNCERTAIN": ["Does anyone know the meeting time?", "Link please."],
}
# trend -> state of the first and of the second half of the period
SHAPES = {"NO_TREND": None, "TOWARDS_DEPRESSION": ("STABLE", "DEPRESSIVE"), "TOWARDS_MANIA": ("STABLE", "HYPOMANIC"),
          "FLUCTUATING": ("HYPOMANIC", "DEPRESSIVE")}


def build(path: str | Path, n_authors: int = 20, periods_per_author: int = 6, seed: int = 0) -> Path:
    """Write the synthetic database to ``path`` (overwriting it) and return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    rng = random.Random(seed)
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    rec_id, post_no = 0, 0
    origin = datetime(2024, 1, 1, tzinfo=timezone.utc)
    for author in range(1, n_authors + 1):
        con.execute("INSERT INTO authors VALUES (?, ?)", (author, rng.choice(["verified", "probable"])))
        start = origin + timedelta(days=rng.randrange(60))
        for k in range(periods_per_author):
            win = start + timedelta(days=14 * k)
            trend = rng.choices(list(SHAPES), weights=[6, 2, 2, 2])[0]
            shape = SHAPES[trend]
            dominant = rng.choice(["STABLE", "DEPRESSIVE", "HYPOMANIC", "MANIC", "UNCERTAIN"]) if shape is None else shape[1]
            n_posts = 1 if shape is None and rng.random() < 0.3 else rng.randint(2, 6)
            rec_id += 1
            period_id = rec_id
            con.execute(
                "INSERT INTO analysis_records VALUES (?, ?, ?, ?, 0, ?, ?)",
                (period_id, author, PERIOD_STRATEGY, PERIOD_PROMPT,
                 json.dumps({"dominant_state": dominant, "trend_direction": trend, "confidence": 0.8,
                             "opposite_pole_symptoms": [], "change_points": [], "trend_summary": "Synthetic period."}),
                 win.astimezone(WINDOW_TZ).strftime("%Y-%m-%d %H:%M:%S")))
            last_submission = None
            for j in range(n_posts):
                state = dominant if shape is None else shape[0 if j < n_posts / 2 else 1]
                created = (win + timedelta(days=13.5 * (j + 0.5) / n_posts)).timestamp()
                post_no += 1
                rid = f"syn{post_no}"
                text = rng.choice(TEXTS[state])
                if j == 0 or rng.random() < 0.3:
                    con.execute("INSERT INTO submissions VALUES (?, ?, ?, ?, ?, 0)", (rid, author, "Update", text, created))
                    target, last_submission = "post", rid
                else:
                    con.execute("INSERT INTO comments VALUES (?, ?, ?, ?, ?, NULL, 0)",
                                (rid, author, text, created, last_submission))
                    target = "comment"
                con.execute("INSERT INTO analysis_targets VALUES (?, ?, ?)", (period_id, rid, target))
                rec_id += 1
                con.execute("INSERT INTO analysis_records VALUES (?, ?, ?, ?, 0, ?, NULL)",
                            (rec_id, author, POST_STRATEGY, POST_PROMPT, json.dumps({"state": state})))
                con.execute("INSERT INTO analysis_targets VALUES (?, ?, ?)", (rec_id, rid, target))
    con.commit()
    con.close()
    return path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="runs/synthetic.db")
    p.add_argument("--authors", type=int, default=20)
    p.add_argument("--periods", type=int, default=6, help="periods per author")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    print(f"wrote {build(args.out, args.authors, args.periods, args.seed)}")


if __name__ == "__main__":
    main()
