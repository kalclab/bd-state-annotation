import pytest
import main as m

def test_dispatch_maps_known_tasks():
    assert set(m.TASKS) == {"single", "trend", "verify", "deid"}

def test_dispatch_calls_selected_runner(monkeypatch):
    called = {}
    monkeypatch.setitem(m.TASKS, "single", lambda: called.setdefault("single", True))
    m.dispatch("single")
    assert called["single"] is True

def test_dispatch_rejects_unknown_task():
    with pytest.raises(SystemExit):
        m.dispatch("bogus")

def test_model_forwards_options_to_the_step(monkeypatch, tmp_path):
    out = tmp_path / "corpus.db"
    m.dispatch_model(["synthetic", "--out", str(out), "--authors", "2", "--periods", "2"])
    assert out.exists()

def test_model_rejects_unknown_step():
    with pytest.raises(SystemExit) as exc:
        m.dispatch_model(["bogus"])
    assert exc.value.code == 2

def test_model_steps_exist():
    import pathlib
    for step in m.MODEL_STEPS:
        assert (pathlib.Path(m.__file__).parent / "src" / "trend_model" / f"{step}.py").exists()
