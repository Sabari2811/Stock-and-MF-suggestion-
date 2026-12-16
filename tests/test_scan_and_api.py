import os

import pytest
from fastapi.testclient import TestClient

from app.core.models import SignalAction, Timeframe
from app.data.demo_provider import DemoProvider
from app.services.scan import run_scan


@pytest.mark.parametrize("tf", [Timeframe.INTRADAY, Timeframe.SWING])
@pytest.mark.parametrize("exchange", ["NSE", "BSE", "NSE+BSE"])
def test_demo_scan_end_to_end(tf, exchange):
    r = run_scan(DemoProvider(), exchange, tf, limit=20)
    assert r.diagnostics["requested"] == 20
    assert r.diagnostics["returned"] == len(r.signals) > 0
    assert not r.sectors.empty
    for s in r.signals:
        if s.action in (SignalAction.BUY, SignalAction.ACCUMULATE):
            assert s.risk.stop_loss < s.price <= s.risk.target_1 or s.risk.stop_loss < s.risk.entry_low < s.risk.target_1
        if s.action == SignalAction.SELL:
            assert s.risk.target_1 < s.risk.entry_low and s.risk.stop_loss > s.risk.entry_high
    if exchange == "NSE+BSE":
        assert "BSE only" in set(r.table()["listing"])


def test_api_and_dashboard_pipeline_agree(monkeypatch):
    monkeypatch.setenv("STOCK_PROVIDER", "demo")
    from app.main import app

    client = TestClient(app)
    assert client.get("/health").json()["provider"] == "Demo"
    body = client.get("/api/v1/signals/SWING", params={"exchange": "NSE", "limit": 15}).json()
    direct = run_scan(DemoProvider(), "NSE", Timeframe.SWING, 15)
    assert [(s["symbol"], s["action"]) for s in body["signals"]] == [(s.symbol, s.action.value) for s in direct.signals]
    assert client.get("/api/v1/signals/SWING", params={"exchange": "LSE"}).status_code == 422


def test_streamlit_dashboard_renders_in_demo_mode(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("STOCK_PROVIDER", "demo")
    monkeypatch.delenv("INDSTOCKS_TOKEN", raising=False)
    monkeypatch.setattr("app.news.context._fetch", lambda url: [])
    monkeypatch.setattr("app.market.context._yahoo_snapshot", lambda: __import__("pandas").DataFrame())
    at = AppTest.from_file(os.path.join(os.path.dirname(__file__), "..", "streamlit_app.py"), default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    assert any("Market regime" == m.label for m in at.metric)
    at.radio(key="mode").set_value("Swing").run()
    assert not at.exception
    at.selectbox(key="universe").set_value("NSE+BSE").run()
    assert not at.exception
    at.number_input(key="capital").set_value(300000).run()
    assert not at.exception


def test_api_sizes_positions_when_capital_given(monkeypatch):
    monkeypatch.setenv("STOCK_PROVIDER", "demo")
    from app.main import app

    body = TestClient(app).get("/api/v1/signals/SWING", params={"limit": 20, "capital": 500000, "risk_pct": 1}).json()
    actionable = [s for s in body["signals"] if s["risk"]["stop_loss"] is not None and s["action"] != "SELL"]
    assert actionable
    for s in actionable:
        r = s["risk"]
        assert r["quantity"] is not None and r["capital_at_risk"] <= 5000 + 1
        assert r["partial_exit_pct"] == 50 and r["trail_atr"] > 0
