from datetime import datetime, timezone
from types import SimpleNamespace

import pandas as pd

from app.core.models import RiskPlan, Signal, SignalAction, Timeframe
import pytest

from app.paper.tracker import PaperBook, summarize


@pytest.fixture(autouse=True)
def _both_modes(monkeypatch):
    monkeypatch.setenv("PAPER_MODES", "swing,intraday")


def test_default_paper_mode_is_swing_only(tmp_path, monkeypatch):
    monkeypatch.delenv("PAPER_MODES")
    book = PaperBook("2026-12-17", tmp_path)
    assert book.record(_result([_signal("AAA", SignalAction.BUY)], "2026-12-17T03:50:00+00:00")) == 0


def _signal(symbol, action, qty=100):
    plan = RiskPlan(entry_low=99.5, entry_high=100.5, stop_loss=98.0, target_1=103.0, target_2=105.0,
                    partial_exit_pct=50, breakeven_after_t1=True, trail_atr=1.0, square_off_ist="15:20", quantity=qty)
    return Signal(symbol=symbol, exchange="NSE", timeframe=Timeframe.INTRADAY, action=action, score=80, confidence=60,
                  risk=plan, generated_at=datetime.now(timezone.utc), price=100.0)


def _result(signals, at):
    return SimpleNamespace(timeframe=Timeframe.INTRADAY, signals=signals,
                           context=SimpleNamespace(regime=SimpleNamespace(value="BULLISH")),
                           diagnostics={"generated_at": at})


class Provider:
    def __init__(self, candles):
        self.candles = candles

    def history(self, code, timeframe):
        return self.candles


def _bars(day, rows):
    idx = pd.date_range(f"{day} 04:00", periods=len(rows), freq="15min", tz="UTC")  # 09:30 IST onwards
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx).assign(volume=1000)


def test_record_dedupes_and_ignores_rerun(tmp_path):
    day = "2026-12-17"
    at = "2026-12-17T03:50:00+00:00"
    book = PaperBook(day, tmp_path)
    res = _result([_signal("AAA", SignalAction.BUY), _signal("BBB", SignalAction.WATCH)], at)
    assert book.record(res) == 1
    assert book.record(res) == 0  # cached scan on rerun
    assert book.record(_result([_signal("AAA", SignalAction.BUY)], "2026-12-17T04:20:00+00:00")) == 0
    assert len(PaperBook(day, tmp_path).signals) == 1
    assert len(PaperBook(day, tmp_path).data["scans"]) == 2


def test_replay_books_target1_then_breakeven(tmp_path):
    day = "2026-12-17"
    book = PaperBook(day, tmp_path)
    book.record(_result([_signal("AAA", SignalAction.BUY)], "2026-12-17T03:50:00+00:00"))
    bars = _bars(day, [(100, 100.4, 99.8, 100.2), (100.2, 103.5, 100.1, 103.2), (103.2, 103.3, 99.9, 100.0)])
    df = book.evaluate(Provider(bars))
    row = df.iloc[0]
    assert row.status == "closed" and bool(row.t1_hit)
    assert row.net_pnl > 0 and row.costs > 0
    s = summarize(df)
    assert s["closed"] == 1 and s["wins"] == 1 and round(s["net"], 2) == round(row.net_pnl, 2)


def test_waiting_and_data_error(tmp_path):
    day = "2026-12-17"
    book = PaperBook(day, tmp_path)
    book.record(_result([_signal("AAA", SignalAction.BUY)], "2026-12-17T09:00:00+00:00"))
    df = book.evaluate(Provider(_bars(day, [(100, 101, 99, 100)])))
    assert df.iloc[0].status == "waiting"

    class Broken:
        def history(self, *a):
            raise RuntimeError("boom")
    assert PaperBook(day, tmp_path).evaluate(Broken()).iloc[0].status.startswith("data error")
    assert summarize(pd.DataFrame())["net"] == 0


def test_replay_includes_bar_forming_at_scan_time(tmp_path):
    day = "2026-12-17"
    book = PaperBook(day, tmp_path)
    # scanned at 09:37 IST, inside the 09:30 bar, which fills and hits the stop
    book.record(_result([_signal("AAA", SignalAction.BUY)], "2026-12-17T04:07:00+00:00"))
    bars = _bars(day, [(100, 100.2, 97.5, 97.8), (97.8, 98.0, 97.0, 97.5)])
    row = book.evaluate(Provider(bars)).iloc[0]
    assert row.status == "closed" and row.exit_reason == "stop-loss" and row.exit_time == "09:30"


def test_one_minute_bars_resolve_target_before_stop(tmp_path):
    day = "2026-12-17"
    at = "2026-12-17T04:00:00+00:00"  # 09:30 IST
    # 15m view: one bar touches both T1 (103) and the stop (98) -> stop-first guess
    m15 = _bars(day, [(100, 103.5, 97.5, 98.5)])
    # 1m view of the same bar: fill, rally through T1, then fall back
    idx = pd.date_range(f"{day} 04:00", periods=4, freq="1min", tz="UTC")
    m1 = pd.DataFrame({"open": [100, 101, 103.2, 100.5], "high": [101, 103.5, 103.3, 100.6],
                       "low": [99.8, 100.9, 100.4, 97.5], "close": [101, 103.2, 100.5, 98.5]}, index=idx).assign(volume=1)

    class OneMinute(Provider):
        def history_between(self, code, interval, start, end):
            assert interval == "1minute"
            return m1

    book = PaperBook(day, tmp_path)
    book.record(_result([_signal("AAA", SignalAction.BUY)], at))
    coarse = book.evaluate(Provider(m15)).iloc[0]
    fine = book.evaluate(OneMinute(m15)).iloc[0]
    assert coarse.bars == "15m" and coarse.exit_reason == "stop-loss" and coarse.net_pnl < 0
    assert fine.bars == "1m" and bool(fine.t1_hit) and fine.exit_reason in ("breakeven stop", "trailing stop") and fine.net_pnl > 0
