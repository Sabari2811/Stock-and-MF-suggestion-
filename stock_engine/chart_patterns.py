"""Triangles and flags on daily, weekly and 15-minute candles.

Both are found by fitting a line over the highs and a line under the lows, using only candles
before the one being judged. Distances are in ATR (a normal candle's range), so the same rules
fit every stock and timeframe. Only upward breakouts count, because the engine only buys.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

BREAKOUT_VOLUME = 1.5  # times normal
TOUCH = 0.5  # ATRs a swing point may lie off its line
GROUP = {
    "Ascending triangle": "Triangle", "Symmetrical triangle": "Triangle", "Descending triangle": "Triangle",
    "Bull flag": "Flag", "Pennant": "Flag",
}


@dataclass(frozen=True)
class Shape:
    shortest: int  # candles in a triangle
    longest: int
    flag: int  # most candles in a flag
    pole: int  # most candles in the sharp rise before it


DAILY, WEEKLY, MINUTES_15 = Shape(15, 60, 15, 10), Shape(8, 40, 8, 6), Shape(15, 75, 20, 12)
SIDE = 2  # candles on each side of a swing high or low


@dataclass(frozen=True)
class Found:
    name: str
    status: str  # "breakout" or "forming"
    level: float  # the upper line at this candle
    stop: float


def swings(h, l) -> tuple[np.ndarray, np.ndarray]:
    """Swing highs and lows. Of equal neighbours only the first counts."""
    n, k = len(h), SIDE
    high, low = np.zeros(n, bool), np.zeros(n, bool)
    if n > 2 * k:
        mid = slice(k, n - k)
        high[mid] = np.all([h[mid] > h[k - d: n - k - d] for d in range(1, k + 1)] +
                           [h[mid] >= h[k + d: n - k + d] for d in range(1, k + 1)], axis=0)
        low[mid] = np.all([l[mid] < l[k - d: n - k - d] for d in range(1, k + 1)] +
                          [l[mid] <= l[k + d: n - k + d] for d in range(1, k + 1)], axis=0)
    return np.flatnonzero(high), np.flatnonzero(low)


def _fit(x, y) -> tuple[float, float]:
    """Slope and intercept of the least-squares line."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = x - x.mean()
    slope = (d @ (y - y.mean())) / (d @ d)
    return slope, y.mean() - slope * x.mean()


def closing_lines(h, l, c, a, i, highs, lows, shape: Shape):
    """Pairs of lines that close in on each other up to candle i-1, longest first:
    (upper line, how far it rises, how far the lower one rises)."""
    known = i - 1 - SIDE  # a swing point shows only SIDE candles later
    H = highs[(highs >= i - shape.longest) & (highs <= known)]
    L = lows[(lows >= i - shape.longest) & (lows <= known)]
    for start in np.union1d(H, L):
        if i - start < shape.shortest:
            return
        top, bottom = H[H >= start], L[L >= start]
        if len(top) < 2 or len(bottom) < 2:
            return
        apart = shape.shortest / 3
        if len(top) + len(bottom) < 5 or np.ptp(top) < apart or np.ptp(bottom) < apart:
            continue
        up, down = _fit(top, h[top]), _fit(bottom, l[bottom])
        line = lambda fit, x: fit[0] * x + fit[1]  # noqa: E731
        if np.abs(h[top] - line(up, top)).max() > TOUCH * a or np.abs(l[bottom] - line(down, bottom)).max() > TOUCH * a:
            continue
        x = np.arange(start, i)
        if (c[x] > line(up, x) + TOUCH * a).any() or (c[x] < line(down, x) - TOUCH * a).any():
            continue
        wide, now = line(up, start) - line(down, start), line(up, i) - line(down, i)
        if wide < 3 * a or not 0 < now <= 0.65 * wide:
            continue
        yield up, up[0] * (i - start), down[0] * (i - start)


def _triangle(h, l, c, a, i, highs, lows, shape: Shape):
    """The longest triangle ending at candle i-1: (name, upper line)."""
    for up, rise_top, rise_bottom in closing_lines(h, l, c, a, i, highs, lows, shape):
        if rise_top > a or rise_bottom < -a:
            continue
        if rise_top >= -a and rise_bottom > a:
            return "Ascending triangle", up
        if rise_top < -a and rise_bottom > a:
            return "Symmetrical triangle", up
        if rise_top < -a:
            return "Descending triangle", up
    return None


def _flag(h, l, c, a, i, shape: Shape):
    """A sharp rise, then a short drift down or sideways that gives back no more than half."""
    if i < shape.flag + shape.pole:
        return None
    first = i - shape.flag
    top = first + int(np.argmax(h[first:i]))
    if i - top < 5:  # the top and at least four candles of rest
        return None
    pole_from = top - shape.pole
    pole = h[top] - l[pole_from: top + 1].min()
    if h[pole_from: top].max() >= h[top] or pole < 5 * a or l[top + 1: i].min() < h[top] - pole / 2:
        return None
    x = np.arange(top + 1, i)
    slope, base = _fit(x, h[x])
    if slope * len(x) > TOUCH * a:
        return None
    base += (h[x] - slope * x - base).max()  # lift the line to sit on the highest candle
    rising = _fit(x, l[x])[0] * len(x) > TOUCH * a
    return ("Pennant" if rising and slope < 0 else "Bull flag"), (slope, base)


def status_at(name: str, line: tuple[float, float], c, a, ratio, i: int, near: float = 3) -> Found | None:
    """Whether candle i breaks the pattern's upper line on volume, or is within `near` ATRs below it."""
    slope, base = line
    level, before = slope * i + base, slope * (i - 1) + base
    if c[i] > level:
        if c[i - 1] <= before and ratio[i] >= BREAKOUT_VOLUME:
            return Found(name, "breakout", level, level - a)
    elif c[i] >= level - near * a:
        return Found(name, "forming", level, level - a)
    return None


def judge(h, l, c, atr, ratio, i: int, swing, shape: Shape) -> Found | None:
    """What candle i shows. `ratio` is its volume against normal."""
    a = atr[i - 1]
    if i < shape.shortest or not a > 0:
        return None
    for shape_found in (_flag(h, l, c, a, i, shape), _triangle(h, l, c, a, i, *swing, shape)):
        hit = shape_found and status_at(*shape_found, c, a, ratio, i)
        if hit and (hit.name, hit.status) != ("Descending triangle", "forming"):  # that one usually breaks down
            return hit
    return None


def breakouts(candles: dict[str, pd.DataFrame], atr: pd.DataFrame, shape, judge=judge) -> dict[str, pd.DataFrame]:
    """Every past breakout, as date x stock tables of the level, the stop and the pattern's name."""
    volume = candles["volume"]
    ratios = volume / volume.rolling(20, min_periods=20).mean().shift(1)
    out = {f: np.full(atr.shape, np.nan) for f in ("level", "stop")} | {"name": np.full(atr.shape, None, object)}
    tables = [candles[f].to_numpy(float) for f in ("high", "low", "close")] + [atr.to_numpy(), ratios.to_numpy()]
    for j in range(atr.shape[1]):
        listed = np.flatnonzero(~np.isnan(tables[2][:, j]))
        if not len(listed):
            continue
        s = listed[0]
        h, l, c, a, r = (t[s:, j] for t in tables)
        swing = swings(h, l)
        for i in np.flatnonzero((r >= BREAKOUT_VOLUME) & (c > np.r_[np.nan, c[:-1]])):
            hit = judge(h, l, c, a, r, i, swing, shape)
            if hit and hit.status == "breakout":
                out["level"][s + i, j], out["stop"][s + i, j] = hit.level, hit.stop
                out["name"][s + i, j] = hit.name
    return {f: pd.DataFrame(t, index=atr.index, columns=atr.columns) for f, t in out.items()}


def in_session(f: pd.DataFrame, atr: pd.Series, ratio: pd.Series, shape: Shape) -> tuple[Found, pd.Timestamp] | None:
    """The last session's first breakout that still held at its close, else the pattern on its last candle."""
    h, l, c = (f[x].to_numpy(float) for x in ("high", "low", "close"))
    a, r, swing, days = atr.to_numpy(float), ratio.to_numpy(float), swings(h, l), f.index.normalize()
    for i in np.flatnonzero((days == days[-1]) & (r >= BREAKOUT_VOLUME)):
        hit = judge(h, l, c, a, r, i, swing, shape)
        if hit and hit.status == "breakout" and c[-1] > hit.level:
            return hit, f.index[i]
    hit = judge(h, l, c, a, r, len(c) - 1, swing, shape)
    return (hit, f.index[-1]) if hit and hit.status == "forming" else None


def latest(f: pd.DataFrame, atr: pd.Series, ratio: pd.Series, shape, judge=judge) -> Found | None:
    """The pattern on one stock's last candle."""
    h, l, c = (f[x].to_numpy(float) for x in ("high", "low", "close"))
    return judge(h, l, c, atr.to_numpy(float), ratio.to_numpy(float), len(c) - 1, swings(h, l), shape) if len(c) else None
