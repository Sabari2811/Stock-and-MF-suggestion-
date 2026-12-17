import pandas as pd

from app.backtest.engine import (
    BacktestConfig, BacktestResult, apply_capital_limit, backtest_symbol, daily_contexts, rs_series, summarize,
)
from app.core.models import GlobalContext, MarketRegime, Timeframe
from app.data.demo_provider import synthetic_candles
from app.signals.engine import relative_strength_score


def test_rs_series_matches_live_function_on_last_bar():
    s = synthetic_candles("AAA", "swing", 0.001)
    b = synthetic_candles("NIFTY", "swing", 0.0003)
    assert rs_series(s, b, Timeframe.SWING).iloc[-1] == relative_strength_score(s, b, Timeframe.SWING)


def test_no_look_ahead_future_bars_do_not_change_past_signals():
    candles = synthetic_candles("ETERNAL", "swing", 0.0014)
    cfg = BacktestConfig(Timeframe.SWING)
    ctx = lambda ts: GlobalContext(regime=MarketRegime.BULLISH, source="t")  # noqa: E731
    full, _ = backtest_symbol("X", candles, cfg, ctx, None)
    cut = candles.index[300]
    early, _ = backtest_symbol("X", candles[candles.index <= cut], cfg, ctx, None)
    closed_before_cut = [t for t in full if t["exit_time"] < cut]
    assert [t["signal_time"] for t in closed_before_cut] == [t["signal_time"] for t in early if t["exit_time"] < cut]


def test_backtest_trades_are_sequential_and_costed():
    candles = synthetic_candles("SBIN", "swing", 0.0010)
    cfg = BacktestConfig(Timeframe.SWING)
    trades, counts = backtest_symbol("SBIN", candles, cfg, lambda ts: GlobalContext(regime=MarketRegime.BULLISH, source="t"), None)
    assert trades and sum(counts.values()) > len(trades)
    for a, b in zip(trades, trades[1:]):
        assert b["entry_time"] > a["exit_time"]  # one position per stock at a time
    for t in trades:
        assert t["signal_time"] < t["entry_time"]  # enter on a later bar than the signal
        assert t["costs"] > 0 and abs(t["net_pnl"] - (t["gross_pnl"] - t["costs"])) < 0.02


def test_capital_limit_skips_overlapping_trades():
    ts = pd.Timestamp("2026-01-01", tz="UTC")
    d = pd.Timedelta(days=1)
    trades = pd.DataFrame([
        {"entry_time": ts, "exit_time": ts + 5 * d, "position_value": 600, "score": 80, "net_pnl": 10},
        {"entry_time": ts + d, "exit_time": ts + 3 * d, "position_value": 600, "score": 70, "net_pnl": 10},
        {"entry_time": ts + 6 * d, "exit_time": ts + 7 * d, "position_value": 600, "score": 70, "net_pnl": 10},
    ])
    kept, skipped = apply_capital_limit(trades, 1000)
    assert skipped == 1 and len(kept) == 2


def test_daily_contexts_flag_high_risk_on_vix_spike():
    idx = pd.bdate_range("2026-01-01", periods=40, tz="UTC")
    nifty = pd.DataFrame({"close": [100 + i * 0.1 for i in range(40)]}, index=idx)
    vix = pd.DataFrame({"close": [14] * 39 + [25]}, index=idx)
    ctx = daily_contexts(nifty, vix)
    assert ctx[idx[-1]].regime == MarketRegime.HIGH_RISK
    assert ctx[idx[-2]].regime != MarketRegime.HIGH_RISK


def test_summary_stats():
    ts = pd.Timestamp("2026-01-01", tz="UTC")
    trades = pd.DataFrame([
        {"entry_time": ts, "exit_time": ts + pd.Timedelta(days=2), "net_pnl": 2000.0, "gross_pnl": 2100.0, "costs": 100.0,
         "r_multiple": 2.0, "t1_hit": True, "bars_held": 2, "signal": "BUY", "exit_reason": "target 2", "regime": "BULLISH"},
        {"entry_time": ts, "exit_time": ts + pd.Timedelta(days=3), "net_pnl": -1000.0, "gross_pnl": -900.0, "costs": 100.0,
         "r_multiple": -1.0, "t1_hit": False, "bars_held": 3, "signal": "BUY", "exit_reason": "stop-loss", "regime": "NEUTRAL"},
    ])
    s = summarize(BacktestResult(BacktestConfig(Timeframe.SWING, capital=100_000), trades, 0))
    assert s["net_pnl"] == 1000 and s["win_rate_pct"] == 50 and s["profit_factor"] == 2.0
    assert s["max_drawdown_pct"] < 0


def test_backtest_ends_at_last_finished_session():
    from datetime import datetime, timezone

    from app.backtest.run import last_closed_session_end

    # 11:15 IST on 17 Dec: today's session is still running, so end at 16 Dec close.
    assert last_closed_session_end(datetime(2026, 12, 17, 5, 45, tzinfo=timezone.utc)) == datetime(2026, 12, 16, 10, 0, tzinfo=timezone.utc)
    # 16:00 IST: today's session is finished.
    assert last_closed_session_end(datetime(2026, 12, 17, 10, 30, tzinfo=timezone.utc)) == datetime(2026, 12, 17, 10, 0, tzinfo=timezone.utc)
