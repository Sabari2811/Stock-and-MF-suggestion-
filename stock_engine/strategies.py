"""The rules. Backtests and live suggestions both call these functions."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from stock_engine import base_patterns, chart_patterns, price_action
from stock_engine.panel import Panel

SHAPES = {"chart-patterns": chart_patterns, "base-patterns": base_patterns}  # setups drawn as shapes
MIN_DAILY_VALUE = 25e7  # Rs 25 crore median traded per day, so orders can be filled


def sma(x, n: int):
    return x.rolling(n, min_periods=n).mean()


def atr(p: Panel, n: int = 14) -> pd.DataFrame:
    return average_range(p.high, p.low, p.close, n)


def average_range(high, low, close, n: int = 14) -> pd.DataFrame:
    prev = close.shift(1)
    true_range = np.maximum(high - low, np.maximum((high - prev).abs(), (low - prev).abs()))
    return true_range.ewm(alpha=1 / n, min_periods=n, adjust=False).mean()


def rsi(close: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    move = close.diff()
    gain = move.clip(lower=0).ewm(alpha=1 / n, min_periods=n, adjust=False).mean()
    loss = (-move.clip(upper=0)).ewm(alpha=1 / n, min_periods=n, adjust=False).mean()
    return 100 * gain / (gain + loss)


def liquid(p: Panel) -> pd.DataFrame:
    return p.member & (p.value.rolling(60, min_periods=40).median() >= MIN_DAILY_VALUE)


def market_ok(p: Panel, days: int) -> pd.Series:
    return p.benchmark > sma(p.benchmark, days)


# Swing ----------------------------------------------------------------------
@dataclass(frozen=True)
class SwingRules:
    setup: str = "breakout"  # or "pullback", "dry-up", "support", "price-action", "chart-patterns", "base-patterns"
    stop_atr: float = 2.0
    target_r: float | None = 2.0  # profit target as a multiple of the risk; None = trail only
    trail_atr: float | None = None  # stop follows the highest close by this many ATRs
    max_days: int = 20
    max_gap_atr: float = 0.5  # don't chase: skip if it opens further than this above the signal close


@dataclass
class SwingSignals:
    entry: pd.DataFrame  # bool: buy at the next open
    rank: pd.DataFrame  # higher is better
    atr: pd.DataFrame
    checks: dict[str, pd.DataFrame]  # every condition, for explanations
    risk: pd.DataFrame  # rupees between the entry and its first stop
    patterns: dict[str, dict[str, pd.DataFrame]] = field(default_factory=dict)  # pattern setups only, by timeframe


def swing_signals(p: Panel, rules: SwingRules) -> SwingSignals:
    c, a = p.close, atr(p)
    ma20, ma50, ma200 = sma(c, 20), sma(c, 50), sma(c, 200)
    strength = (c / c.shift(60) - 1).sub(p.benchmark / p.benchmark.shift(60) - 1, axis=0)
    ok = market_ok(p, 50)
    checks = {
        "liquid": liquid(p),
        "NIFTY above its 50-day average": pd.DataFrame({s: ok for s in c.columns}, index=c.index),
    }
    uptrend = {
        "uptrend (price > 50-day > 200-day average)": (c > ma50) & (ma50 > ma200),
        "beating NIFTY over 60 days": strength > 0,
    }
    turned_up = c > p.high.shift(1)
    if rules.setup == "price-action":
        scans = [lambda x, r, f=f: price_action.scan(x, r, f) for f in (price_action.DAILY, price_action.WEEKLY)]
        return _on_patterns(p, a, strength / (a / c), checks | {"not loss-making": p.sound}, *scans)
    if rules.setup in SHAPES:
        kind = SHAPES[rules.setup]
        scans = [lambda x, r, f=f: chart_patterns.breakouts(x, r, f, kind.judge) for f in (kind.DAILY, kind.WEEKLY)]
        return _on_patterns(p, a, strength / (a / c), checks | {"not loss-making": p.sound}, *scans)
    if rules.setup == "breakout":
        checks |= uptrend | {
            "highest close in 50 days": c > c.rolling(50).max().shift(1),
            "volume at least 1.5x normal": p.volume > 1.5 * sma(p.volume, 20).shift(1),
            "not stretched (within 3 ATR of 20-day average)": c < ma20 + 3 * a,
        }
    elif rules.setup == "pullback":
        checks |= uptrend | {
            "dipped to the 20-day average in the last 3 days": (p.low <= ma20).rolling(3).max() == 1,
            "turned up: closed above yesterday's high": turned_up,
            "not overbought (RSI below 65)": rsi(c) < 65,
        }
    elif rules.setup == "dry-up":
        spike = (p.volume > 2.5 * sma(p.volume, 20).shift(1)) & (c > c.shift(1))
        normal = sma(p.volume, 50).shift(11)  # volume before the two-week window began
        checks |= {
            "price above its 50-day average": c > ma50,
            "volume spike of 2.5x on an up day, 4 to 10 sessions ago": spike.shift(4).rolling(7).max() == 1,
            "volume dried up: last 3 days below 0.7x normal": sma(p.volume, 3) < 0.7 * normal,
            "consolidating: last 4 closes within 1.5 ATR": c.rolling(4).max() - c.rolling(4).min() < 1.5 * a,
        }
    elif rules.setup == "support":
        # A price floor: the lows of 1-4 months ago and of 4-12 months ago agree within 4%.
        recent, older = p.low.shift(20).rolling(60).min(), p.low.shift(80).rolling(170).min()
        floor = np.minimum(recent, older)
        held = (np.maximum(recent, older) / floor < 1.04) & (c > floor)
        rising = (ma200 > ma200.shift(20)) & (c > ma200)
        low3 = p.low.rolling(3).min()
        checks |= {
            "touched a year-old price floor or a rising 200-day average in the last 3 days":
                (held & (low3 < 1.03 * floor)) | (rising & (low3 < 1.01 * ma200)),
            "bounced: closed above yesterday's high": turned_up,
        }
    else:
        raise ValueError(f"Unknown setup {rules.setup!r}")
    checks["not loss-making"] = p.sound
    return SwingSignals(_all(checks) & a.notna(), strength / (a / c), a, checks, rules.stop_atr * a)


def _all(checks: dict[str, pd.DataFrame]) -> pd.DataFrame:
    first, *rest = checks.values()
    out = first.copy()
    for check in rest:
        out &= check
    return out


MIN_RISK_ATR = 1.5  # a tighter stop would be hit by ordinary noise
MAX_RISK_ATR = 5


def _on_patterns(p: Panel, a: pd.DataFrame, rank: pd.DataFrame, checks: dict, scan_daily, scan_weekly) -> SwingSignals:
    """Signals from a pattern scan. A scan returns tables with at least the `level` and the `stop`."""
    c = p.close
    columns = c.columns[checks["liquid"].any()]
    daily = {f: getattr(p, f)[columns] for f in ("open", "high", "low", "close", "volume")}
    weekly = price_action.weekly_candles(p, columns)
    found = {"daily": scan_daily(daily, a[columns])}
    week = scan_weekly(weekly, average_range(weekly["high"], weekly["low"], weekly["close"]))
    # A weekly pattern stays open for the week after it, unless the price falls back or runs away.
    signal_close = weekly["close"]
    week = {f: t.reindex(c.index, method="ffill", limit=4) for f, t in week.items()}
    signal_close = signal_close.reindex(c.index, method="ffill", limit=4)
    live = (c[columns] > week["level"]) & (c[columns] <= signal_close + a[columns])
    found["weekly"] = {f: t.where(live) for f, t in week.items()}

    found = {k: {f: t.reindex(columns=c.columns) for f, t in v.items()} for k, v in found.items()}
    on = {k: v["level"].notna() for k, v in found.items()}
    risk = c - found["daily"]["stop"].where(on["daily"], found["weekly"]["stop"])
    checks |= {
        "a daily or weekly pattern": on["daily"] | on["weekly"],
        "stop within 5 ATR": risk <= MAX_RISK_ATR * a,
    }
    risk = risk.clip(lower=MIN_RISK_ATR * a)
    return SwingSignals(_all(checks) & a.notna(), rank, a, checks, risk, found)


# Long term --------------------------------------------------------------------
@dataclass(frozen=True)
class LongTermRules:
    lookbacks: tuple[int, ...] = (252,)  # momentum windows in trading days, skipping the last month
    holdings: int = 15
    keep_within: int = 30  # keep a holding until it falls below this rank, to limit churn
    market_filter: bool = False  # no new purchases while NIFTY is below its 200-day average


def long_term_scores(p: Panel, rules: LongTermRules) -> pd.DataFrame:
    """Risk-adjusted momentum; blank when a stock does not qualify that day."""
    c = p.close
    volatility = c.pct_change(fill_method=None).rolling(252, min_periods=200).std() * np.sqrt(252)
    score = sum((c.shift(21) / c.shift(n) - 1) / volatility for n in rules.lookbacks) / len(rules.lookbacks)
    return score.where(liquid(p) & p.sound & (c > sma(c, 200)))


# Undervalued --------------------------------------------------------------------
def value_scores(p: Panel) -> pd.DataFrame:
    """0-100: half for a low price against earnings, half for a high return on equity.

    Only sound companies are scored, and only if cheaper than the typical stock of their
    kind. Lenders are compared with lenders, because debt is their raw material.
    """
    f = p.facts
    lender = f["lender"]
    sound = (
        (f["earnings"] > 0) & (f["latest_profit"] >= f["previous_profit"])
        & (f["roe"] >= np.where(lender, 0.12, 0.15))
        & (lender | ((f["debt_to_equity"] <= 1) & (f["cash_flow"] > 0)))
    )
    pool = liquid(p) & (f["earnings"] > 0)
    out = pd.DataFrame(np.nan, index=p.close.index, columns=p.close.columns)
    for group in (lender, ~lender):
        pe, roe = f["pe"].where(pool & group), f["roe"].where(pool & group)
        cheap = pe.lt(pe.median(axis=1), axis=0)
        score = 50 * (1 - pe.rank(axis=1, pct=True)) + 50 * roe.rank(axis=1, pct=True)
        out = out.fillna(score.where(sound & cheap))
    return out
