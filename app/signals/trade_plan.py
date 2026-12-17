"""Trade management: partial booking, breakeven + trailing stop, time limits,
position sizing, and a bar-by-bar simulator that applies exactly these rules.

Rules (per side, after the entry/stop/targets from ``engine.risk_plan``):

* Book ``PARTIAL_EXIT_PCT`` (50%) at Target 1 and move the stop on the rest to
  the entry price (breakeven).
* After Target 1, trail the stop ``TRAIL_ATR_MULT`` x ATR behind the best
  close (1x intraday, 2x swing). The stop only ever tightens.
* Exit the rest at Target 2.
* Time limits: intraday positions are squared off at 15:20 IST. Swing BUY/SELL
  exit if Target 1 is not reached in 10 sessions; ACCUMULATE gets 20. After
  Target 1 the runner is closed after 20 more sessions.
* ACCUMULATE buys in three equal tranches across the entry zone.
* Sizing: quantity = (capital x risk %) / (entry - stop), capped so one
  position never exceeds ``max_position_pct`` of capital. No leverage.
"""
from __future__ import annotations

import math

import pandas as pd

from app.core.models import RiskPlan, SignalAction, Sizing, Timeframe

PARTIAL_EXIT_PCT = 50.0
TRAIL_ATR_MULT = {Timeframe.INTRADAY: 1.0, Timeframe.SWING: 2.0}
MAX_HOLD = {  # bars before Target 1 must be hit
    (Timeframe.SWING, SignalAction.BUY): 10,
    (Timeframe.SWING, SignalAction.SELL): 10,
    (Timeframe.SWING, SignalAction.ACCUMULATE): 20,
}
MAX_HOLD_AFTER_T1 = {Timeframe.SWING: 20}
FILL_WINDOW_BARS = {Timeframe.INTRADAY: 4, Timeframe.SWING: 3}
SQUARE_OFF_IST = "15:20"


def manage(plan: RiskPlan, side: SignalAction, timeframe: Timeframe, atr_value: float | None, price: float,
           sizing: Sizing | None = None) -> RiskPlan:
    if plan.stop_loss is None or side not in (SignalAction.BUY, SignalAction.SELL, SignalAction.ACCUMULATE):
        return plan
    a = atr_value if atr_value and atr_value > 0 else price * 0.01
    updates: dict = {
        "partial_exit_pct": PARTIAL_EXIT_PCT,
        "breakeven_after_t1": True,
        "trail_atr": round(TRAIL_ATR_MULT[timeframe] * a, 2),
        "max_hold_bars": MAX_HOLD.get((timeframe, side)),
        "max_hold_after_t1_bars": MAX_HOLD_AFTER_T1.get(timeframe),
        "square_off_ist": SQUARE_OFF_IST if timeframe == Timeframe.INTRADAY else None,
    }
    if side == SignalAction.ACCUMULATE:
        lo, hi = plan.entry_low, plan.entry_high
        updates["tranches"] = [round(hi, 2), round((lo + hi) / 2, 2), round(lo, 2)]
    plan = plan.model_copy(update=updates)
    if sizing is not None:
        if side == SignalAction.SELL and timeframe == Timeframe.SWING:
            plan = plan.model_copy(update={"sizing_note": "Swing SELL = exit or avoid; cash shorts can't be held overnight, so no size."})
        else:
            plan = plan.model_copy(update=position_size(plan, sizing))
    return plan


def position_size(plan: RiskPlan, sizing: Sizing) -> dict:
    entry = (plan.entry_low + plan.entry_high) / 2
    per_share_risk = abs(entry - plan.stop_loss)
    if per_share_risk <= 0 or entry <= 0:
        return {"quantity": 0, "sizing_note": "Stop equals entry; cannot size."}
    risk_budget = sizing.capital * sizing.risk_pct / 100
    by_risk = math.floor(risk_budget / per_share_risk)
    by_capital = math.floor(sizing.capital * sizing.max_position_pct / 100 / entry)
    qty = max(0, min(by_risk, by_capital))
    if qty == 0:
        note = "Capital too small for one share within the risk limits."
    elif by_capital < by_risk:
        note = f"Capped at {sizing.max_position_pct:g}% of capital per position."
    else:
        note = f"Sized so a stop-out loses about {sizing.risk_pct:g}% of capital."
    return {
        "quantity": qty,
        "position_value": round(qty * entry, 2),
        "capital_at_risk": round(qty * per_share_risk, 2),
        "sizing_note": note,
    }


def plan_text(plan: RiskPlan, side: SignalAction, timeframe: Timeframe) -> list[str]:
    """Plain-language steps for the dashboard."""
    if plan.stop_loss is None:
        return []
    short = side == SignalAction.SELL
    steps = []
    if plan.tranches:
        steps.append("Enter in 3 equal parts at " + ", ".join(f"{t:,.2f}" for t in plan.tranches) + ".")
    else:
        steps.append(f"Enter between {plan.entry_low:,.2f} and {plan.entry_high:,.2f}; skip if not filled within "
                     f"{FILL_WINDOW_BARS[timeframe]} {'candles' if timeframe == Timeframe.INTRADAY else 'sessions'}.")
    steps.append(f"Stop-loss {plan.stop_loss:,.2f} on the full position.")
    steps.append(f"At Target 1 ({plan.target_1:,.2f}) {'cover' if short else 'sell'} {plan.partial_exit_pct:g}% and move the stop to your entry price.")
    steps.append(f"Trail the rest {plan.trail_atr:,.2f} {'above the lowest' if short else 'below the highest'} close; exit at Target 2 ({plan.target_2:,.2f}).")
    if plan.square_off_ist:
        steps.append(f"Square off anything still open by {plan.square_off_ist} IST.")
    if plan.max_hold_bars:
        steps.append(f"If Target 1 is not hit within {plan.max_hold_bars} sessions, exit at that day's close.")
    if plan.max_hold_after_t1_bars:
        steps.append(f"Close the trailing half after {plan.max_hold_after_t1_bars} more sessions at most.")
    if plan.quantity is None and plan.sizing_note:
        steps.append(plan.sizing_note)
    if plan.quantity is not None:
        per_part = f", about {plan.quantity // 3} per part" if plan.tranches and plan.quantity >= 3 else ""
        steps.append(f"Quantity {plan.quantity}{per_part} (≈₹{plan.position_value or 0:,.0f}; ≈₹{plan.capital_at_risk or 0:,.0f} at risk). {plan.sizing_note}")
    return steps


def _is_square_off_bar(ts: pd.Timestamp) -> bool:
    t = ts.tz_convert("Asia/Kolkata") if ts.tzinfo else ts
    return (t.hour, t.minute) >= (15, 15)


def simulate(plan: RiskPlan, side: SignalAction, timeframe: Timeframe, candles: pd.DataFrame) -> dict:
    """Replay the plan on the candles that come AFTER the signal bar.

    Conservative ordering inside one bar: the stop is checked before targets,
    so a bar that touches both counts as a stop. Returns the realised result in
    R (multiples of the initial per-share risk) plus an event log.
    """
    if plan.stop_loss is None or candles.empty:
        return {"status": "no_trade", "r": 0.0, "events": []}
    short = side == SignalAction.SELL
    sign = -1 if short else 1
    events: list[str] = []

    # 1. Fill
    fill_idx, entry = None, None
    pullback_fill = False
    for i, (ts, bar) in enumerate(candles.iloc[: FILL_WINDOW_BARS[timeframe]].iterrows()):
        if timeframe == Timeframe.INTRADAY and _is_square_off_bar(ts):
            break  # no new intraday entries in the square-off bar
        if (bar.open >= plan.stop_loss) if short else (bar.open <= plan.stop_loss):
            # Opened beyond the stop: the setup failed before any fill. Treating
            # it as a fill would book a loss from prices printed before entry.
            return {"status": "not_filled", "r": 0.0, "events": [f"{ts}: opened past the stop, skipped"]}
        if bar.low <= plan.entry_high and bar.high >= plan.entry_low:
            entry = min(max(bar.open, plan.entry_low), plan.entry_high)
            # Opened on the target side of the zone and pulled back into it: the
            # bar's favourable extreme may have printed before the fill.
            pullback_fill = (bar.open < plan.entry_low) if short else (bar.open > plan.entry_high)
            fill_idx = i
            events.append(f"{ts}: filled at {entry:.2f}")
            break
    if fill_idx is None:
        return {"status": "not_filled", "r": 0.0, "events": ["entry zone not reached"]}

    risk = abs(entry - plan.stop_loss)
    stop, remaining, realised = plan.stop_loss, 1.0, 0.0
    t1_hit, best_close, bars_held, bars_after_t1 = False, entry, 0, 0
    entry_time = candles.index[fill_idx]
    exit_time = None

    def close_out(price: float, frac: float, why: str, ts) -> None:
        nonlocal remaining, realised, exit_time
        realised += frac * sign * (price - entry)
        remaining -= frac
        exit_time = ts
        events.append(f"{ts}: {why} {frac:.0%} at {price:.2f}")

    status, reason = "closed", None
    for ts, bar in candles.iloc[fill_idx:].iterrows():
        bars_held += 1
        fill_bar = bars_held == 1
        if timeframe == Timeframe.INTRADAY and _is_square_off_bar(ts):
            # Square off at the bar's open, before anything else in that bar happens.
            reason = "square-off"
            close_out(bar.open, remaining, "square-off", ts)
            break
        hit_stop = bar.high >= stop if short else bar.low <= stop
        if hit_stop:
            # A gap through the stop fills at the open, not the stop price.
            gap = (bar.open > stop) if short else (bar.open < stop)
            reason = "trailing stop" if t1_hit and stop != entry else ("breakeven stop" if t1_hit else "stop-loss")
            close_out(bar.open if gap else stop, remaining, "stop", ts)
            break
        if fill_bar and pullback_fill:
            continue  # can't tell if the high/low came before the fill; check targets from the next bar
        hit_t1 = bar.low <= plan.target_1 if short else bar.high >= plan.target_1
        if not t1_hit and hit_t1:
            close_out(plan.target_1, plan.partial_exit_pct / 100, "target 1", ts)
            t1_hit, stop = True, entry
            best_close = bar.close
        if t1_hit:
            hit_t2 = bar.low <= plan.target_2 if short else bar.high >= plan.target_2
            if hit_t2:
                reason = "target 2"
                close_out(plan.target_2, remaining, "target 2", ts)
                break
            best_close = min(best_close, bar.close) if short else max(best_close, bar.close)
            trail = best_close + plan.trail_atr if short else best_close - plan.trail_atr
            stop = min(stop, trail) if short else max(stop, trail)
            bars_after_t1 += 1
        if not t1_hit and plan.max_hold_bars and bars_held >= plan.max_hold_bars:
            reason = "time limit"
            close_out(bar.close, remaining, "time limit", ts)
            break
        if t1_hit and plan.max_hold_after_t1_bars and bars_after_t1 >= plan.max_hold_after_t1_bars:
            reason = "time limit after T1"
            close_out(bar.close, remaining, "time limit after T1", ts)
            break
    else:
        # Data ran out: mark the rest to the last close.
        status, reason = "open", "open at end of data"
        last_ts = candles.index[-1]
        if remaining > 1e-9:
            close_out(float(candles["close"].iloc[-1]), remaining, "marked to market", last_ts)
    return {
        "status": status,
        "r": round(realised / risk, 3) if risk else 0.0,
        "pnl_per_share": realised,
        "entry_price": float(entry),
        "entry_time": entry_time,
        "exit_time": exit_time,
        "t1_hit": t1_hit,
        "exit_reason": reason,
        "bars_held": bars_held,
        "events": events,
    }
