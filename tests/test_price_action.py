import numpy as np
import pandas as pd

from app.backtest.engine import BacktestConfig
from app.backtest.price_action import backtest
from app.core.models import Sizing, Timeframe
from app.strategies import price_action as pa


def frame(closes, spread=0.004):
    c = np.asarray(closes, float)
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) * (1 + spread)
    l = np.minimum(o, c) * (1 - spread)
    idx = pd.bdate_range("2025-01-01", periods=len(c), tz="UTC")
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": 1e5}, index=idx)


def cup_series():
    run_up = np.linspace(70, 100, 80)
    cup = 100 - 22 * np.sin(np.linspace(0, np.pi, 60))           # rounded 22% base
    handle = np.array([99.5, 98.5, 97.5, 97.0, 97.5, 98.0, 98.5])
    breakout = np.array([102.5])
    return np.r_[run_up, cup, handle, breakout]


def test_cup_and_handle_detected_on_breakout_close_only():
    df = frame(cup_series())
    t = len(df) - 1
    s = pa.detect(df, t)
    assert s is not None and s.pattern == "cup and handle"
    assert s.stop < s.trigger < s.level * 1.05 and s.target > s.trigger
    assert pa.detect(df.iloc[:-1], t - 1) is None  # no signal before the breakout bar


def test_trendline_breakout():
    up = np.linspace(80, 100, 40)
    # falling highs: 100 -> 92 with swings, then a break higher
    swings = np.r_[np.linspace(100, 90, 8), np.linspace(90, 96, 6), np.linspace(96, 86, 8),
                   np.linspace(86, 92, 6), np.linspace(92, 85, 6), np.linspace(85, 89, 5)]
    df = frame(np.r_[up, swings, [93.5]])
    s = pa.trendline_breakout(*(df[k].to_numpy() for k in ("open", "high", "low", "close")), len(df) - 1)
    assert s is not None and s.trigger > s.level and s.stop < s.trigger


def test_plan_sizes_and_orders_levels():
    s = pa.Setup("cup and handle", 100.0, 95.0, 120.0, 99.0, "")
    p = pa.plan(s, 2.0, Sizing(capital=1_000_000))
    assert p.stop_loss < p.entry_low <= p.entry_high < p.target_1 < p.target_2
    entry = (p.entry_low + p.entry_high) / 2
    assert p.quantity == int(10_000 // (entry - 95.0))  # 1% of 10L / per-share risk, under the 25% cap


def test_sector_filter_and_buy_only_backtest():
    good = frame(np.r_[cup_series(), np.linspace(103, 125, 15)])
    flat = frame(np.linspace(60, 40, len(good)) + np.sin(np.arange(len(good))) * 0.3)  # falling sector
    candles = {"A": good, "A2": good * 1.0, "A3": good * 1.0, "A4": good * 1.0,
               "B": flat, "B2": flat, "B3": flat, "B4": flat}
    sectors = {k: ("Tech" if k.startswith("A") else "Banks") for k in candles}
    cfg = BacktestConfig(timeframe=Timeframe.SWING)
    trades, counts = backtest(candles, sectors, good.index[0], cfg)
    assert counts["setups"] >= 1 and not trades.empty
    assert set(trades["sector"]) == {"Tech"}          # falling sector never qualifies
    assert (trades["net_pnl"] > 0).all()              # breakout ran to target

