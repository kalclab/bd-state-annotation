"""Load 14-day period records, their posts and labels from the corpus database.

The corpus is a SQLite file that is not released; README.md lists the tables
and columns this module reads.
"""
from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

TREND_LABELS = ["NO_TREND", "FLUCTUATING", "TOWARDS_DEPRESSION", "TOWARDS_MANIA"]
STATE_LABELS = ["STABLE", "DEPRESSIVE", "HYPOMANIC", "MANIC", "UNCERTAIN"]
POST_STATE_LABELS = ["STABLE", "DEPRESSIVE", "HYPOMANIC", "MANIC", "UNCERTAIN"]

PERIOD_STRATEGY = "period_14d_trend"
PERIOD_PROMPT = "improved_v2"  # prompt_version key of the period-level records
POST_STRATEGY = "single"
POST_PROMPT = "improved_v6"  # prompt_version key of the post-level records

WINDOW_SECONDS = 14 * 24 * 3600
# analysis_records.time_window_start is stored as naive local time (JST);
# with this offset the first window of each author starts at its first post.
WINDOW_TZ = timezone(timedelta(hours=9))
# Number of per-post time features produced by `time_features`.
N_TIME_FEATURES = 4


@dataclass
class Post:
    reddit_id: str
    is_submission: bool
    created_utc: float
    text: str
    post_state: str | None = None  # single-post LLM label, used only by the auxiliary loss
    parent_text: str = ""  # parent comment or parent submission snippet for comment replies
    parent_by_self: bool = False  # True if replying to the same author's own post/comment


@dataclass
class Period:
    record_id: int
    author_id: int
    trend: str
    dominant: str
    window_start: float  # epoch seconds
    posts: list[Post] = field(default_factory=list)
    confidence: float = 1.0  # LLM self-reported confidence of the period label (0-1)


def _connect(db_path: str | Path) -> sqlite3.Connection:
    # Read-only: the training code must never modify the research DB.
    return sqlite3.connect(f"file:{Path(db_path).resolve()}?mode=ro", uri=True)


def load_periods(
    db_path: str | Path,
    verification_statuses: tuple[str, ...] = ("verified", "probable"),
    min_periods_per_author: int = 2,
) -> list[Period]:
    """Return active period records with their non-deleted posts sorted by time.

    Corpus definition: authors classified as
    verified or probable, excluding authors with fewer than two periods that
    contain posts (105 authors, 1,794 periods).
    """
    con = _connect(db_path)
    q = ",".join("?" * len(verification_statuses))
    rows = con.execute(
        f"""
        SELECT r.id, r.author_id, r.llm_result, r.time_window_start
        FROM analysis_records r JOIN authors a ON a.id = r.author_id
        WHERE r.strategy = ? AND r.prompt_version = ? AND r.is_outdated = 0
          AND a.verification_status IN ({q})
        ORDER BY r.id
        """,
        (PERIOD_STRATEGY, PERIOD_PROMPT, *verification_statuses),
    ).fetchall()

    targets: dict[int, list[tuple[str, str]]] = {}
    for analysis_id, reddit_id, target_type in con.execute(
        """
        SELECT t.analysis_id, t.reddit_id, t.target_type
        FROM analysis_targets t JOIN analysis_records r ON r.id = t.analysis_id
        WHERE r.strategy = ? AND r.prompt_version = ? AND r.is_outdated = 0
        """,
        (PERIOD_STRATEGY, PERIOD_PROMPT),
    ):
        targets.setdefault(analysis_id, []).append((reddit_id, target_type))

    all_submissions = {
        rid: (aid, title or "", body or "", utc, bool(is_del))
        for rid, aid, title, body, utc, is_del in con.execute(
            "SELECT reddit_id, author_id, title, selftext, created_utc, is_deleted FROM submissions"
        )
    }
    all_comments = {
        rid: (aid, body or "", utc, sub_id, par_id, bool(is_del))
        for rid, aid, body, utc, sub_id, par_id, is_del in con.execute(
            "SELECT reddit_id, author_id, body, created_utc, submission_id, parent_id, is_deleted FROM comments"
        )
    }
    post_states = dict(
        con.execute(
            """
            SELECT t.reddit_id, json_extract(r.llm_result, '$.state')
            FROM analysis_targets t JOIN analysis_records r ON r.id = t.analysis_id
            WHERE r.strategy = ? AND r.prompt_version = ? AND r.is_outdated = 0
            """,
            (POST_STRATEGY, POST_PROMPT),
        )
    )
    con.close()

    def _clean_text(s: str) -> str:
        s = (s or "").strip()
        return "" if s in ("[deleted]", "[removed]") else s

    periods: list[Period] = []
    for record_id, author_id, llm_raw, window_start in rows:
        llm = json.loads(llm_raw or "{}")
        trend, dominant = llm.get("trend_direction"), llm.get("dominant_state")
        if trend not in TREND_LABELS or dominant not in STATE_LABELS:
            continue
        posts = []
        for reddit_id, target_type in targets.get(record_id, []):
            if target_type == "post" and reddit_id in all_submissions:
                _, title, body, utc, is_del = all_submissions[reddit_id]
                if is_del:
                    continue
                text = f"{title}\n\n{body}".strip()
                posts.append(Post(reddit_id, True, float(utc), text))
            elif target_type != "post" and reddit_id in all_comments:
                _, body, utc, sub_id, par_id, is_del = all_comments[reddit_id]
                if is_del:
                    continue
                p_txt, p_self = "", False
                if par_id and par_id in all_comments:
                    p_aid, p_body, _, _, _, _ = all_comments[par_id]
                    cb = _clean_text(p_body)
                    if cb:
                        p_txt = cb
                        p_self = p_aid is not None and p_aid == author_id
                if not p_txt and sub_id and sub_id in all_submissions:
                    s_aid, s_title, s_body, _, _ = all_submissions[sub_id]
                    st, sb = _clean_text(s_title), _clean_text(s_body)
                    comb = f"{st} — {sb}" if (st and sb) else (st or sb)
                    if comb:
                        p_txt = comb
                        p_self = s_aid is not None and s_aid == author_id
                posts.append(Post(reddit_id, False, float(utc), body.strip(),
                                  parent_text=p_txt, parent_by_self=p_self))
        if not posts:
            continue
        for p in posts:
            state = post_states.get(p.reddit_id)
            p.post_state = state if state in POST_STATE_LABELS else None
        posts.sort(key=lambda p: (p.created_utc, p.reddit_id))
        ws = datetime.strptime(window_start[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=WINDOW_TZ).timestamp()
        conf = llm.get("confidence")
        conf = float(conf) if isinstance(conf, (int, float)) else 1.0
        periods.append(Period(record_id, author_id, trend, dominant, ws, posts, conf))

    per_author: dict[int, int] = {}
    for p in periods:
        per_author[p.author_id] = per_author.get(p.author_id, 0) + 1
    return [p for p in periods if per_author[p.author_id] >= min_periods_per_author]


def time_features(posts: list[Post], window_start: float, circadian: bool = False) -> list[list[float]]:
    """Per-post features: position in the 14-day window, gap to previous post, post type, length.

    When `circadian=True`, appends UTC+9 time-of-day (sin/cos) and log window post count.
    The gap of the first post is measured from the window start.
    """
    t0 = window_start
    n_log = math.log1p(len(posts)) / 4.0
    feats, prev = [], t0
    for p in posts:
        offset = min(max((p.created_utc - t0) / WINDOW_SECONDS, 0.0), 1.5)
        gap_h = max(p.created_utc - prev, 0.0) / 3600
        gap = math.log1p(gap_h) / math.log1p(14 * 24)
        length = math.log1p(len(p.text)) / 10
        row = [offset, gap, 1.0 if p.is_submission else 0.0, length]
        if circadian:
            dt = datetime.fromtimestamp(p.created_utc, tz=WINDOW_TZ)
            hr = dt.hour + dt.minute / 60.0
            ang = 2.0 * math.pi * hr / 24.0
            row.extend([math.sin(ang), math.cos(ang), n_log])
        feats.append(row)
        prev = p.created_utc
    return feats


def load_expert_labels(records_json: str | Path, users_json: str | Path) -> dict[int, dict]:
    """Map analysis_record_id -> {"A": {...}, "B": {...}} from an Argilla snapshot.

    annotator01 is reported as doctor A and annotator02 as doctor B, as in the paper.
    A missing snapshot gives an empty mapping, so runs without expert labels only
    report the scores against the LLM labels.
    """
    if not Path(records_json).exists() or not Path(users_json).exists():
        print(f"[data] no expert labels at {Path(records_json).parent}; skipping the expert comparison")
        return {}
    users = json.loads(Path(users_json).read_text())
    users = users["items"] if isinstance(users, dict) else users
    name = {u["id"]: u["username"] for u in users}
    alias = {"annotator01": "A", "annotator02": "B"}
    out: dict[int, dict] = {}
    for rec in json.loads(Path(records_json).read_text()):
        labels = {}
        for resp in rec["responses"]:
            who = alias.get(name.get(resp["user_id"], ""))
            if who and resp.get("status") == "submitted":
                v = resp["values"]
                labels[who] = {
                    "dominant": v["dominant_state"]["value"],
                    "trend": v["trend_direction"]["value"],
                }
        out[int(rec["metadata"]["analysis_record_id"])] = labels
    return out
