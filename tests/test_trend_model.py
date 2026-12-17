import pytest

torch = pytest.importorskip("torch")

from src.trend_model.data import N_TIME_FEATURES, STATE_LABELS, TREND_LABELS  # noqa: E402
from src.trend_model.model import HEADS, TemporalTrendModel  # noqa: E402


@pytest.mark.parametrize("head", HEADS)
def test_heads_return_one_logit_row_per_period(head):
    torch.manual_seed(0)
    model = TemporalTrendModel(emb_dim=16, n_time=N_TIME_FEATURES, n_trend=len(TREND_LABELS),
                               n_state=len(STATE_LABELS), head=head, hidden=32).eval()
    emb = torch.randn(3, 5, 16)
    tfeat = torch.rand(3, 5, N_TIME_FEATURES)
    mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 0, 0, 0], [1, 0, 0, 0, 0]], dtype=torch.bool)
    with torch.no_grad():
        out = model(emb, tfeat, mask)
    assert out["trend"].shape == (3, len(TREND_LABELS))
    assert out["state"].shape == (3, len(STATE_LABELS))
    assert torch.isfinite(out["trend"]).all() and torch.isfinite(out["state"]).all()
