"""Buy-only price-action setups on daily candles: trendlines and cup & handle.

No indicators: every rule is built from highs, lows and closes.

* Trendline breakout: a falling resistance line through two swing highs that
  price has respected; buy on the first bullish close above it.
* Trendline bounce: a rising support line through two higher swing lows; buy
  when price tags the line and closes bullish off it.
* Cup & handle / saucer: a rounded base 12-40% deep with the right rim back
  near the left rim, an optional shallow handle in the upper half, and a
  close above the pivot (handle high / rim).

Stops sit under the price structure (pullback low, line, handle low) and the
second target is the pattern's measured move. ``detect`` only looks at bars up
to and including ``t``; swing points need ``k`` later bars to be confirmed, so
nothing uses future data.

Stock selection (``momentum_ok`` / ``top_sectors``) is price-based too: the
strongest sectors by the median 20-day return of their members, and stocks
in them that are up over 20 and 60 sessions.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from app.core.models import RiskPlan, Sizing
from app.signals.trade_plan import position_size

PIVOT_K = 3          # bars each side for a swing high/low
RIM_K = 5            # wider swing for cup rims
LOOKBACK = 90        # trendline search window (bars)
CUP_MAX = 200        # longest cup + handle (bars)
MIN_STOP_PCT, MAX_STOP_PCT = 1.0, 12.0
T1_R = 1.5           # first target in multiples of risk
ENTRY_BAND_PCT = 1.5  # buy up to this much above the signal close
TRAIL_RANGES = 2.0   # trail = 2 x average daily range after Target 1
MAX_HOLD, MAX_HOLD_AFTER_T1 = 20, 30


@dataclass
class Setup:
    pattern: str
    trigger: float      # signal close
    stop: float
    target: float       # measured move
    level: float        # line / pivot that was broken or held
    note: str


def _pivots(values: np.ndarray, end: int, k: int, start: int, high: bool) -> list[int]:
    """Indices i in [start, end-k] that are the max (min) of values[i-k : i+k+1]."""
    out = []
    for i in range(max(start, k), end - k + 1):
        w = values[i - k: i + k + 1]
        if (values[i] == w.max()) if high else (values[i] == w.min()):
            out.append(i)
    return out


def _line(i1: int, v1: float, i2: int, v2: float):
    slope = (v2 - v1) / (i2 - i1)
    return lambda i: v1 + slope * (np.asarray(i) - i1)


def trendline_breakout(o, h, l, c, t) -> Setup | None:
    piv = _pivots(h, t - 1, PIVOT_K, t - LOOKBACK, high=True)
    if len(piv) < 2:
        return None
    p2 = piv[-1]
    earlier = [p for p in piv if p <= p2 - 5]
    if not earlier:
        return None
    p1 = max(earlier, key=lambda p: h[p])
    if h[p2] >= h[p1]:
        return None
    line = _line(p1, h[p1], p2, h[p2])
    span = np.arange(p1 + 1, t)
    if np.any(c[span] > line(span) * 1.002):  # line must have held as resistance
        return None
    if not (c[t] > line(t) and c[t - 1] <= line(t - 1) and c[t] > o[t]):
        return None
    stop = float(l[p2: t + 1].min())
    height = float(np.max(line(np.arange(p1, t + 1)) - l[p1: t + 1]))
    return Setup("trendline breakout", float(c[t]), stop, float(line(t)) + height, float(line(t)),
                 f"Closed above the falling trendline from {h[p1]:.2f} through {h[p2]:.2f}.")


def trendline_bounce(o, h, l, c, t) -> Setup | None:
    piv = _pivots(l, t - 1, PIVOT_K, t - LOOKBACK, high=False)
    if len(piv) < 2:
        return None
    q1, q2 = piv[-2], piv[-1]
    if q2 - q1 < 5 or l[q2] <= l[q1] or t - q2 < 3:
        return None
    line = _line(q1, l[q1], q2, l[q2])
    span = np.arange(q1 + 1, t)
    if np.any(c[span] < line(span) * 0.995):  # support must have held
        return None
    lv = float(line(t))
    if not (lv * 0.985 <= l[t] <= lv * 1.01 and c[t] > o[t] and c[t] > c[t - 1]):
        return None
    stop = min(float(l[t]), lv) * 0.99
    highs = _pivots(h, t - 1, PIVOT_K, t - LOOKBACK, high=True)
    above = [h[p] for p in highs if h[p] > c[t]]
    risk = c[t] - stop
    target = float(max(above)) if above else float(c[t] + 3 * risk)
    return Setup("trendline bounce", float(c[t]), stop, target, lv,
                 f"Held the rising trendline through {l[q1]:.2f} and {l[q2]:.2f} and closed bullish.")


def cup_and_handle(o, h, l, c, t) -> Setup | None:
    rims = _pivots(h, t - 35, RIM_K, t - CUP_MAX, high=True)
    for a in reversed(rims):
        left = h[a]
        b = a + 1 + int(np.argmin(l[a + 1: t - 2]))
        if b - a < 10:
            continue
        bottom = l[b]
        depth = (left - bottom) / left
        if not 0.12 <= depth <= 0.40:
            continue
        r = b + 1 + int(np.argmax(h[b + 1: t]))
        right = h[r]
        if right < left * 0.93 or right > left * 1.03 or r - b < 8:
            continue
        if not 0.4 <= (r - b) / (b - a) <= 2.5:
            continue
        if h[a + 1: r].max() > left * 1.02:      # no higher high inside the cup
            continue
        cup_closes = c[a: r + 1]
        if np.mean(cup_closes <= bottom + 0.4 * (left - bottom)) < 0.25:  # rounded, not a V
            continue
        handle_bars = t - 1 - r
        if handle_bars > 25:
            continue
        if handle_bars >= 3:
            handle_low = float(l[r: t].min())
            if handle_low < bottom + 0.5 * (left - bottom) or (right - handle_low) / right > 0.15:
                continue
            pivot, stop, name = float(h[r: t].max()), handle_low, "cup and handle"
        else:
            pivot, stop, name = float(max(left, right)), float(l[t - 10: t + 1].min()), "cup / saucer breakout"
        if not (c[t] > pivot and c[t - 1] <= pivot and c[t] > o[t]):
            return None
        return Setup(name, float(c[t]), stop, pivot + (left - bottom), pivot,
                     f"{depth:.0%}-deep base over {r - a} sessions, broke the {pivot:.2f} pivot.")
    return None


DETECTORS = (cup_and_handle, trendline_breakout, trendline_bounce)


def detect(df: pd.DataFrame, t: int) -> Setup | None:
    """First valid setup on bar ``t`` (cup first, then trendline breakout, then bounce)."""
    if t < 60:
        return None
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    for fn in DETECTORS:
        s = fn(o, h, l, c, t)
        if s is None:
            continue
        stop_pct = (s.trigger - s.stop) / s.trigger * 100
        if MIN_STOP_PCT <= stop_pct <= MAX_STOP_PCT:
            return s
    return None


def momentum_ok(close: pd.Series, t: int) -> bool:
    if t < 60:
        return False
    return close.iloc[t] > close.iloc[t - 20] and close.iloc[t] > close.iloc[t - 60]


def sector_strength(closes: pd.DataFrame, sectors: dict[str, str], min_members: int = 4) -> pd.DataFrame:
    """Per day and sector: median 20-day return of members and share of members that are up."""
    ret20 = closes.pct_change(20, fill_method=None) * 100
    cols = {}
    for sec in sorted({s for s in sectors.values() if s}):
        members = [s for s in closes.columns if sectors.get(s) == sec]
        if len(members) < min_members:
            continue
        r = ret20[members]
        cols[(sec, "median")] = r.median(axis=1)
        cols[(sec, "breadth")] = (r > 0).sum(axis=1) / r.notna().sum(axis=1).replace(0, np.nan)
    return pd.DataFrame(cols)


def top_sectors(strength: pd.DataFrame, day, n: int = 3) -> list[str]:
    if strength.empty or day not in strength.index:
        return []
    row = strength.loc[day]
    med = row.xs("median", level=1).dropna()
    breadth = row.xs("breadth", level=1)
    ok = med[(med > 0) & (breadth.reindex(med.index) >= 0.5)]
    return list(ok.sort_values(ascending=False).index[:n])


def avg_range(h: np.ndarray, l: np.ndarray, t: int, n: int = 14) -> float:
    return float(np.mean(h[max(0, t - n + 1): t + 1] - l[max(0, t - n + 1): t + 1]))


def plan(setup: Setup, avg_rng: float, sizing: Sizing | None) -> RiskPlan:
    entry_low = setup.trigger
    entry_high = round(setup.trigger * (1 + ENTRY_BAND_PCT / 100), 2)
    risk = setup.trigger - setup.stop
    t1 = setup.trigger + T1_R * risk
    t2 = max(setup.target, t1 + 0.5 * risk)
    p = RiskPlan(entry_low=round(entry_low, 2), entry_high=entry_high, stop_loss=round(setup.stop, 2),
                 target_1=round(t1, 2), target_2=round(t2, 2), risk_reward=T1_R,
                 partial_exit_pct=50, breakeven_after_t1=True, trail_atr=round(TRAIL_RANGES * avg_rng, 2),
                 max_hold_bars=MAX_HOLD, max_hold_after_t1_bars=MAX_HOLD_AFTER_T1)
    if sizing:
        p = p.model_copy(update=position_size(p, sizing))
    return p
