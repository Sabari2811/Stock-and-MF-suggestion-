import pandas as pd
import pytest

from app.core.models import RiskPlan, SignalAction, Sizing, Timeframe
from app.signals.engine import risk_plan
from app.signals.trade_plan import manage, plan_text, position_size, simulate

D = Timeframe.SWING
I = Timeframe.INTRADAY


def plan(side=SignalAction.BUY, tf=D, sizing=None):
    return manage(risk_plan(100.0, 2.0, side, tf), side, tf, 2.0, 100.0, sizing)


def bars(rows, freq="1D", start="2026-12-01"):
    idx = pd.date_range(start, periods=len(rows), freq=freq, tz="UTC")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx).assign(volume=1000)


def test_management_fields_by_timeframe():
    s = plan()
    assert s.partial_exit_pct == 50 and s.breakeven_after_t1
    assert s.trail_atr == 4.0 and s.max_hold_bars == 10 and s.square_off_ist is None
    i = plan(tf=I)
    assert i.trail_atr == 2.0 and i.square_off_ist == "15:20" and i.max_hold_bars is None
    a = plan(SignalAction.ACCUMULATE)
    assert len(a.tranches) == 3 and a.tranches[0] > a.tranches[2] and a.max_hold_bars == 20


def test_position_size_by_risk_and_capital_cap():
    p = plan()  # entry mid 99.85, stop 97.0 -> 2.85 risk per share
    sized = position_size(p, Sizing(capital=100_000, risk_pct=1, max_position_pct=100))
    assert sized["quantity"] == 350 and sized["capital_at_risk"] <= 1000
    capped = position_size(p, Sizing(capital=100_000, risk_pct=1, max_position_pct=10))
    assert capped["quantity"] == 100 and "Capped" in capped["sizing_note"]
    assert position_size(p, Sizing(capital=50, risk_pct=1))["quantity"] == 0


def test_manage_with_sizing_fills_quantity_and_text():
    p = plan(sizing=Sizing(capital=200_000))
    assert p.quantity and p.position_value <= 50_000
    assert any("Quantity" in t for t in plan_text(p, SignalAction.BUY, D))


def test_stop_out_loses_one_r():
    p = plan()
    r = simulate(p, SignalAction.BUY, D, bars([[99.85, 100, 99.5, 99.8], [99.8, 100, 96.0, 96.5]]))
    assert r["status"] == "closed" and r["r"] == pytest.approx(-1.0, abs=0.05)


def test_partial_at_t1_then_breakeven_stop():
    p = plan()
    path = [[99.85, 100, 99.5, 99.8], [100, p.target_1 + 0.1, 99.9, p.target_1], [p.target_1, p.target_1, 99.0, 99.2]]
    r = simulate(p, SignalAction.BUY, D, bars(path))
    assert any("target 1 50%" in e for e in r["events"])
    assert any("stop" in e for e in r["events"][-1:])
    assert 0.75 <= r["r"] <= 0.85  # half at 1.5R, rest stopped at breakeven or the slightly higher trail


def test_trailing_stop_locks_gains():
    p = plan()
    t1 = p.target_1
    path = [[99.85, 100, 99.5, 99.8], [100, t1 + 0.5, 99.9, t1 + 0.4], [t1, 106.5, t1, 106.0], [106, 106.2, 101.5, 101.8]]
    r = simulate(p, SignalAction.BUY, D, bars(path))
    # trail = 106 - 4 = 102 -> second half exits at 102, above entry
    assert "stop 50% at 102.00" in r["events"][-1]
    assert r["r"] > 0.75


def test_target_two_exits_runner():
    p = plan()
    path = [[99.85, 100, 99.5, 99.8], [100, p.target_2 + 1, 99.9, p.target_2]]
    r = simulate(p, SignalAction.BUY, D, bars(path))
    assert r["r"] == pytest.approx(2.0, abs=0.05)  # 0.5*1.5R + 0.5*2.5R


def test_swing_time_limit_exits_flat_trade():
    p = plan()
    path = [[99.85, 100, 99.5, 99.8]] + [[99.8, 100.5, 99.0, 99.9]] * 15
    r = simulate(p, SignalAction.BUY, D, bars(path))
    assert "time limit" in r["events"][-1] and len(r["events"]) == 2


def test_intraday_square_off():
    p = plan(tf=I)
    path = [[99.85, 100, 99.5, 99.8]] + [[99.8, 100.2, 99.5, 99.9]] * 3
    r = simulate(p, SignalAction.BUY, I, bars(path, freq="15min", start="2026-12-16 09:00"))  # last bar 09:45 UTC = 15:15 IST
    assert "square-off" in r["events"][-1]


def test_entry_not_filled():
    p = plan()
    r = simulate(p, SignalAction.BUY, D, bars([[110, 112, 105, 111]] * 5))
    assert r["status"] == "not_filled"


def test_short_side_mirrors():
    p = plan(SignalAction.SELL)
    path = [[100.2, 100.5, 100.0, 100.2], [100, 100.4, p.target_2 - 1, p.target_2]]
    r = simulate(p, SignalAction.SELL, D, bars(path))
    assert r["r"] == pytest.approx(2.0, abs=0.06)


def test_no_trade_has_no_management():
    p = manage(RiskPlan(), SignalAction.WATCH, D, 2.0, 100.0)
    assert p.partial_exit_pct is None and plan_text(p, SignalAction.WATCH, D) == []


def test_accumulate_stop_never_wider_than_three_atr():
    p = risk_plan(300.0, 10.0, SignalAction.ACCUMULATE, D, ema50=160.0)
    assert p.stop_loss == 270.0


def test_swing_sell_is_not_sized_as_a_short():
    p = plan(SignalAction.SELL, D, sizing=Sizing(capital=100_000))
    assert p.quantity is None and "exit or avoid" in p.sizing_note
    assert plan(SignalAction.SELL, I, sizing=Sizing(capital=100_000)).quantity > 0


def test_gap_through_stop_fills_at_open_not_stop():
    p = plan()
    r = simulate(p, SignalAction.BUY, D, bars([[99.85, 100, 99.5, 99.8], [94.0, 95.0, 93.0, 94.5]]))
    assert "stop 100% at 94.00" in r["events"][-1] and r["r"] < -1


def test_open_below_stop_is_skipped_not_booked_as_a_loss():
    # Opens at 94 (below the 97 stop), rallies into the zone: the old code filled
    # at the zone and then "exited" at the 94 open that printed before the fill.
    p = plan()
    r = simulate(p, SignalAction.BUY, D, bars([[94.0, 100.0, 93.0, 99.8], [99.8, 100, 99.5, 99.9]]))
    assert r["status"] == "not_filled" and "opened past the stop" in r["events"][0]


def test_targets_not_credited_on_a_pullback_fill_bar():
    # Opens above the zone, high hits T2, then dips into the zone: order unknown,
    # so no target is booked on that bar.
    p = plan()
    r = simulate(p, SignalAction.BUY, D, bars([[101.0, p.target_2 + 1, 99.6, 100.5]]))
    assert r["exit_reason"] == "open at end of data" and not r["t1_hit"]


def test_targets_still_count_when_filled_at_the_open():
    p = plan()
    r = simulate(p, SignalAction.BUY, D, bars([[99.85, p.target_2 + 1, 99.6, p.target_2]]))
    assert r["exit_reason"] == "target 2"


def test_square_off_happens_before_the_last_bar_trades():
    p = plan(tf=I)
    path = [[99.85, 100, 99.5, 99.8]] * 3 + [[99.8, 100.0, 90.0, 95.0]]  # last bar would hit the stop
    r = simulate(p, SignalAction.BUY, I, bars(path, freq="15min", start="2026-12-16 09:00"))
    assert r["exit_reason"] == "square-off" and "at 99.80" in r["events"][-1]


def test_no_intraday_fill_in_square_off_bar():
    p = plan(tf=I)
    r = simulate(p, SignalAction.BUY, I, bars([[99.85, 100, 99.5, 99.8]], freq="15min", start="2026-12-16 09:45"))
    assert r["status"] == "not_filled"
