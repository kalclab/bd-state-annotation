from src.trend_model.data import (
    N_TIME_FEATURES, STATE_LABELS, TREND_LABELS, load_expert_labels, load_periods, time_features)
from src.trend_model.synthetic import build


def test_load_periods_reads_synthetic_corpus(tmp_path):
    db = build(tmp_path / "corpus.db", n_authors=5, periods_per_author=3)
    periods = load_periods(db)
    assert len(periods) == 15
    assert len({p.author_id for p in periods}) == 5
    for p in periods:
        assert p.trend in TREND_LABELS and p.dominant in STATE_LABELS
        assert p.posts and p.posts[0].is_submission
        times = [q.created_utc for q in p.posts]
        assert times == sorted(times)
        # the first post of a period falls inside its 14-day window
        assert 0 <= times[0] - p.window_start < 14 * 86400
        assert all(q.post_state in STATE_LABELS for q in p.posts)
        # comments carry the submission they reply to, written by the same author
        assert all(q.parent_text and q.parent_by_self for q in p.posts if not q.is_submission)


def test_authors_with_too_few_periods_are_dropped(tmp_path):
    db = build(tmp_path / "corpus.db", n_authors=4, periods_per_author=1)
    assert load_periods(db) == []
    assert len(load_periods(db, min_periods_per_author=1)) == 4


def test_time_features_shape_and_range(tmp_path):
    period = load_periods(build(tmp_path / "corpus.db", n_authors=2, periods_per_author=2))[0]
    feats = time_features(period.posts, period.window_start)
    assert len(feats) == len(period.posts)
    assert all(len(row) == N_TIME_FEATURES for row in feats)
    assert all(0.0 <= row[0] <= 1.5 for row in feats)
    assert len(time_features(period.posts, period.window_start, circadian=True)[0]) == N_TIME_FEATURES + 3


def test_missing_expert_snapshot_gives_no_labels(tmp_path):
    assert load_expert_labels(tmp_path / "records.json", tmp_path / "users.json") == {}
