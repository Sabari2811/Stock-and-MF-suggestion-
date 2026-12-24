"""The rules. Backtests and live suggestions both call these functions."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from stock_engine.panel import Panel

MIN_DAILY_VALUE = 25e7  # Rs 25 crore median traded per day, so orders can be filled


def sma(x, n: int):
    return x.rolling(n, min_periods=n).mean()


def atr(p: Panel, n: int = 14) -> pd.DataFrame:
    prev = p.close.shift(1)
    true_range = np.maximum(p.high - p.low, np.maximum((p.high - prev).abs(), (p.low - prev).abs()))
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
    setup: str = "breakout"  # or "pullback"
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


def swing_signals(p: Panel, rules: SwingRules) -> SwingSignals:
    c, a = p.close, atr(p)
    ma20, ma50, ma200 = sma(c, 20), sma(c, 50), sma(c, 200)
    strength = (c / c.shift(60) - 1).sub(p.benchmark / p.benchmark.shift(60) - 1, axis=0)
    ok = market_ok(p, 50)
    checks = {
        "liquid": liquid(p),
        "NIFTY above its 50-day average": pd.DataFrame({s: ok for s in c.columns}, index=c.index),
        "uptrend (price > 50-day > 200-day average)": (c > ma50) & (ma50 > ma200),
        "beating NIFTY over 60 days": strength > 0,
    }
    if rules.setup == "breakout":
        checks |= {
            "highest close in 50 days": c > c.rolling(50).max().shift(1),
            "volume at least 1.5x normal": p.volume > 1.5 * sma(p.volume, 20).shift(1),
            "not stretched (within 3 ATR of 20-day average)": c < ma20 + 3 * a,
        }
    elif rules.setup == "pullback":
        checks |= {
            "dipped to the 20-day average in the last 3 days": (p.low <= ma20).rolling(3).max() == 1,
            "turned up: closed above yesterday's high": c > p.high.shift(1),
            "not overbought (RSI below 65)": rsi(c) < 65,
        }
    else:
        raise ValueError(f"Unknown setup {rules.setup!r}")
    entry = pd.DataFrame(True, index=c.index, columns=c.columns)
    for check in checks.values():
        entry &= check
    return SwingSignals(entry & a.notna(), strength / (a / c), a, checks)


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
    return score.where(liquid(p) & (c > sma(c, 200)))
