"""Price-action patterns on daily and weekly candles: levels, retests and chart patterns.

Everything is measured in ATR (a normal candle's range), so one set of rules fits every stock and
both timeframes. The rules read only prices and volume up to each candle.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# In order of preference: the first one found sets the level and the stop.
PATTERNS = (
    "Breakout and retest", "Inverse head and shoulders", "Double bottom", "Ascending triangle",
    "Bull flag", "Resistance breakout", "Support bounce",
)
SAME_LEVEL = 0.75  # ATRs: highs or lows this close together are one level
BREAKOUT_VOLUME = 1.5  # times the average of the previous 20 candles
# Fridays when NSE is shut, so that week's candle is finished on Thursday. A holiday missing
# here only delays the weekly patterns by one session.
SHUT_FRIDAYS = {pd.Timestamp("2026-12-25"), pd.Timestamp("2027-03-26")}


@dataclass(frozen=True)
class Frame:
    side: int  # candles on each side that must be lower (higher) for a swing high (low)
    window: int  # how far back a level counts
    apart: int  # least distance between two touches of a level


DAILY, WEEKLY = Frame(side=3, window=120, apart=10), Frame(side=2, window=52, apart=4)


def weekly_candles(p, columns) -> dict[str, pd.DataFrame]:
    """Finished weeks only, labelled by their last session."""
    dates = p.close.index
    week = dates.to_period("W-FRI")
    last = pd.Series(dates, index=dates).groupby(week).last()
    how = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    out = {f: getattr(p, f)[columns].groupby(week).agg(h) for f, h in how.items()}
    friday = week[-1].end_time.normalize()
    unfinished = dates[-1] < friday and not (friday in SHUT_FRIDAYS and dates[-1] == friday - pd.Timedelta(days=1))
    for f, table in out.items():
        table.index = pd.DatetimeIndex(last)
        out[f] = table.iloc[:-1] if unfinished else table
    return out


def find(o, h, l, c, v, atr, frame: Frame):
    """Scan one stock. Returns per candle: a bit for each pattern, the level, the stop and the volume ratio."""
    n = len(c)
    bits, level, stop = np.zeros(n, int), np.full(n, np.nan), np.full(n, np.nan)
    normal = pd.Series(v).rolling(20, min_periods=20).mean().shift(1).to_numpy()
    volume = np.divide(v, normal, out=np.full(n, np.nan), where=normal > 0)
    highs, lows, broken = [], [], []  # swing highs, swing lows, (candle, level) of past breakouts
    k = frame.side
    for i in range(2 * k, n):
        j = i - k  # a swing point is only known `side` candles later
        # Of neighbouring candles with the same high or low, only the first counts.
        if h[j] == h[j: i + 1].max() and h[j] > h[j - k: j].max():
            highs.append(j)
        if l[j] == l[j: i + 1].min() and l[j] < l[j - k: j].min():
            lows.append(j)
        a = atr[i]
        if not a > 0 or not c[i] > c[i - 1]:
            continue
        hits: dict[str, tuple[float, float]] = {}
        near = SAME_LEVEL * a
        tops = [x for x in highs if x >= i - frame.window]
        bases = [x for x in lows if x >= i - frame.window]
        crossed = lambda price: c[i - 1] <= price < c[i]  # noqa: E731

        if volume[i] >= BREAKOUT_VOLUME:
            for top in sorted((x for x in tops if crossed(h[x])), key=lambda x: -h[x]):
                touches = [x for x in tops if -near <= h[x] - h[top] <= 0]
                first = touches[0]
                if touches[-1] - first < frame.apart or c[first:i].max() > h[top]:
                    continue
                price = h[top]
                hits["Resistance breakout"] = (price, price - a)
                rising = [l[x] for x in bases if x > first]
                if len(rising) >= 2 and all(b >= a_ + 0.5 * a for a_, b in zip(rising, rising[1:])):
                    hits["Ascending triangle"] = (price, price - a)
                break
            if len(bases) >= 2:
                p1, p2 = bases[-2:]
                neck, floor = h[p1: p2 + 1].max(), min(l[p1], l[p2])
                if abs(l[p1] - l[p2]) <= near and p2 - p1 >= frame.apart and neck - floor >= 3 * a and crossed(neck):
                    hits["Double bottom"] = (neck, neck - a)
            if len(bases) >= 3:
                p1, p2, p3 = bases[-3:]
                neck = h[p1: p3 + 1].max()
                if l[p2] < min(l[p1], l[p3]) - a and abs(l[p1] - l[p3]) <= 2 * near and crossed(neck):
                    hits["Inverse head and shoulders"] = (neck, neck - a)
            if i >= 25:
                top = i - 15 + int(np.argmax(h[i - 15: i]))
                pole = h[top] - l[top - 10: top + 1].min()
                if i - top >= 4 and pole >= 5 * a and l[top: i].min() >= h[top] - pole / 2 and crossed(h[top]):
                    hits["Bull flag"] = (h[top], h[top] - a)

        turned_up = c[i] > h[i - 1] and c[i] > o[i]
        dip = min(l[i], l[i - 1])
        if turned_up:
            for day, price in broken:
                since = c[day: i]
                if 3 <= i - day <= 15 and dip <= price + 0.5 * a and since.min() >= price - 0.5 * a and c[i] > price:
                    hits["Breakout and retest"] = (price, price - a)
            if volume[i] >= 1:
                for base in sorted(bases, key=lambda x: l[x]):
                    touches = [x for x in bases if 0 <= l[x] - l[base] <= near]
                    first, price = touches[0], l[base]
                    if touches[-1] - first >= frame.apart and abs(dip - price) <= near and c[first:i].min() >= price:
                        hits["Support bounce"] = (price, price - 0.5 * a)
                        break

        fresh = [hits[x][0] for x in hits if x not in ("Support bounce", "Breakout and retest")]
        if fresh:
            broken = [b for b in broken if i - b[0] <= 15] + [(i, max(fresh))]
        for x in hits:
            bits[i] |= 1 << PATTERNS.index(x)
        if hits:
            level[i], stop[i] = hits[next(x for x in PATTERNS if x in hits)]
    return bits, level, stop, volume


def scan(candles: dict[str, pd.DataFrame], atr: pd.DataFrame, frame: Frame) -> dict[str, pd.DataFrame]:
    """`find` for every stock, as date x stock tables."""
    dates, columns = atr.index, atr.columns
    out = {f: np.full(atr.shape, np.nan) for f in ("bits", "level", "stop", "volume_ratio")}
    raw = [candles[f].to_numpy(float) for f in ("open", "high", "low", "close", "volume")] + [atr.to_numpy()]
    for j in range(len(columns)):
        listed = np.flatnonzero(~np.isnan(raw[3][:, j]))
        if len(listed):
            for table, column in zip(out.values(), find(*(x[listed[0]:, j] for x in raw), frame)):
                table[listed[0]:, j] = column
    return {f: pd.DataFrame(t, index=dates, columns=columns) for f, t in out.items()}


def names(bits: float) -> list[str]:
    bits = 0 if np.isnan(bits) else int(bits)
    return [x for n, x in enumerate(PATTERNS) if bits >> n & 1]
