from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import pandas as pd

IST = "Asia/Kolkata"
INTERVAL_MINUTES = {"intraday": 15, "swing": 24 * 60}


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, float("nan"))
    out = 100 - (100 / (1 + rs))
    # No losses in the window means RSI is 100, not NaN.
    return out.where(~(avg_loss.eq(0) & avg_gain.gt(0)), 100.0)


def atr(frame: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_close = frame["close"].shift(1)
    tr = pd.concat(
        [
            frame["high"] - frame["low"],
            (frame["high"] - prev_close).abs(),
            (frame["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()


def _session_keys(index: pd.Index) -> pd.Index:
    if isinstance(index, pd.DatetimeIndex):
        idx = index.tz_localize("UTC") if index.tz is None else index
        return idx.tz_convert(IST).date
    return pd.Index([0] * len(index))


def vwap(frame: pd.DataFrame, session_reset: bool = True) -> pd.Series:
    """Volume-weighted average price.

    With ``session_reset`` (the intraday default) the running sums restart at
    each IST trading day, matching how traders read VWAP. Zero-volume bars do
    not contribute; leading zero-volume bars fall back to the typical price.
    """
    typical = (frame["high"] + frame["low"] + frame["close"]) / 3
    vol = frame["volume"].fillna(0).clip(lower=0)
    pv = typical * vol
    if session_reset:
        keys = _session_keys(frame.index)
        cum_pv = pv.groupby(keys).cumsum()
        cum_v = vol.groupby(keys).cumsum()
    else:
        cum_pv, cum_v = pv.cumsum(), vol.cumsum()
    out = cum_pv / cum_v.replace(0, math.nan)
    return out.fillna(typical)


def drop_incomplete_last(df: pd.DataFrame, timeframe: str, now: datetime | None = None) -> tuple[pd.DataFrame, bool]:
    """Remove the still-forming last candle so signals only use closed bars.

    Returns ``(frame, dropped)``. Intraday bars close ``15`` minutes after their
    start; a daily bar is treated as closed after 15:30 IST on its date.
    """
    if df.empty or not isinstance(df.index, pd.DatetimeIndex):
        return df, False
    now = now or datetime.now(timezone.utc)
    last = df.index[-1]
    last = last.tz_localize("UTC") if last.tz is None else last
    if timeframe == "intraday":
        closes_at = last + timedelta(minutes=INTERVAL_MINUTES["intraday"])
    else:
        day = last.tz_convert(IST).normalize()
        closes_at = day + timedelta(hours=15, minutes=30)
    if pd.Timestamp(now) < closes_at:
        return df.iloc[:-1], True
    return df, False


def enrich(frame: pd.DataFrame, timeframe: str = "intraday") -> pd.DataFrame:
    """Add the indicator columns used by the signal engine.

    Breakout levels are shifted one bar so the current bar never sees itself
    (no look-ahead).
    """
    out = frame.copy()
    out["ema9"] = ema(out["close"], 9)
    out["ema21"] = ema(out["close"], 21)
    out["ema50"] = ema(out["close"], 50)
    out["rsi14"] = rsi(out["close"], 14)
    out["atr14"] = atr(out, 14)
    out["vwap"] = vwap(out, session_reset=(timeframe == "intraday"))
    out["avg_volume20"] = out["volume"].rolling(20).mean().shift(1)
    if timeframe == "intraday" and isinstance(out.index, pd.DatetimeIndex):
        # Volume has a strong time-of-day pattern (the 09:15 bar dwarfs 13:00),
        # so compare each bar with the same slot in up to 5 prior sessions.
        idx = out.index.tz_localize("UTC") if out.index.tz is None else out.index
        slot = idx.tz_convert(IST).strftime("%H:%M")
        same_slot = out["volume"].groupby(slot).transform(lambda v: v.rolling(5, min_periods=2).mean().shift(1))
        out["avg_volume20"] = same_slot.fillna(out["avg_volume20"])
    out["relative_volume"] = out["volume"] / out["avg_volume20"].replace(0, math.nan)
    out["ret_20"] = out["close"].pct_change(20) * 100
    out["high_20"] = out["high"].rolling(20).max().shift(1)
    out["low_20"] = out["low"].rolling(20).min().shift(1)
    return out
