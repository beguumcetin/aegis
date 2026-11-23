from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
VIEWS = ["panel", "canli_senaryo", "model_basarisi"]


@pytest.fixture(autouse=True)
def _mock_env(monkeypatch, tmp_path):
    monkeypatch.setenv("AEGIS_FORCE_MOCK", "1")
    monkeypatch.setenv("AEGIS_FEEDBACK_PATH", str(tmp_path / "feedback.csv"))


@pytest.mark.parametrize("view", VIEWS)
def test_view_runs(view):
    at = AppTest.from_file(str(ROOT / "app" / "views" / f"{view}.py"), default_timeout=60).run()
    assert not at.exception, at.exception


@pytest.mark.parametrize("real", [False, True])
def test_views_on_real_data(monkeypatch, real):
    if real:
        monkeypatch.delenv("AEGIS_FORCE_MOCK", raising=False)
    for view in ("panel", "model_basarisi"):
        at = AppTest.from_file(str(ROOT / "app" / "views" / f"{view}.py"), default_timeout=60).run()
        assert not at.exception, (view, at.exception)


def test_entry_runs():
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=60).run()
    assert not at.exception, at.exception


@pytest.mark.parametrize("real", [False, True])
def test_every_building_on_panel(monkeypatch, real):
    if real:
        monkeypatch.delenv("AEGIS_FORCE_MOCK", raising=False)
    import json
    src = ROOT / "data" / ("demo" if real else "demo_mock") / "buildings.json"
    if not src.exists():
        pytest.skip("no data")
    for b in json.loads(src.read_text(encoding="utf-8")):
        at = AppTest.from_file(str(ROOT / "app" / "views" / "panel.py"), default_timeout=60)
        at.query_params["b"] = b["building_id"]
        at.run()
        assert not at.exception, (b["building_id"], at.exception)


@pytest.mark.parametrize("fault", ["leak", "check_valve", "tank_fault"])
def test_live_scenario_flow(fault):
    at = AppTest.from_file(str(ROOT / "app" / "views" / "canli_senaryo.py"), default_timeout=90).run()
    at.selectbox[1].select(fault).run()
    next(b for b in at.button if b.label == "Senaryoyu hazırla").click().run()
    assert not at.exception, at.exception
    next(b for b in at.button if b.label == "Sonraki gece").click().run()
    assert not at.exception
    next(b for b in at.button if b.label == "Hepsini oynat").click().run()
    assert not at.exception
