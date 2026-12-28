"""Cup and handle, saucers, double bottoms and other bases, on daily and weekly candles.

These take weeks or months to build. As in `chart_patterns`, only candles before the one being
judged are used, distances are in ATR (a normal candle's range), and only upward breakouts count.
The sizes are the usual textbook ones and were not tuned. Rectangles were tried and left out: they were
half of all signals, made nothing in 2023-24, and repeat price action's "Resistance breakout".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from stock_engine.chart_patterns import SIDE, Found, Shape, closing_lines, status_at

GROUP = {
    "Cup and handle": "Cup", "Inverse head and shoulders": "Shoulders", "Triple bottom": "Bottoms",
    "Double bottom": "Bottoms", "Saucer": "Saucer", "Falling wedge": "Wedge",
}


@dataclass(frozen=True)
class Base:
    shortest: int  # candles in a base
    longest: int
    cup: int  # fewest candles in a cup or saucer
    handle: int  # most candles in a handle
    apart: int  # least distance between two bottoms
    before: int  # candles before a cup in which the price must have risen


DAILY, WEEKLY = Base(20, 250, 35, 25, 10, 120), Base(8, 65, 8, 6, 3, 26)
SAME = 1.0  # ATRs: lows (or highs) this close together are one level


def _bowl(h, l, c, a, left: int, right: int, rim: float) -> float | None:
    """The depth of the bowl between two candles, or None if it is not round."""
    inside = slice(left + 1, right)
    low = left + 1 + int(np.argmin(l[inside]))
    depth = rim - l[low]
    if not (depth >= 5 * a and 0.12 <= depth / rim <= 0.5) or not 0.25 <= (low - left) / (right - left) <= 0.75:
        return None
    y = c[left: right + 1]
    # A V spends half its time in the lower half; a bowl spends more.
    if (c[inside] < rim - depth / 2).mean() < 0.6 or c[inside].max() > rim:
        return None
    x = np.linspace(-1, 1, len(y))
    fit = np.polyfit(x, y, 2)
    fits = 1 - ((y - np.polyval(fit, x)) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return depth if fit[0] > 0 and fits >= 0.7 else None


def _cup(h, l, c, a, i, highs, lows, base: Base) -> float | None:
    """After a rise, a bowl between two rims of similar height, then a dip that stays in its upper half."""
    for right in highs[(highs >= i - base.handle) & (highs < i - SIDE)][::-1]:
        if h[right + 1: i].max() > h[right]:
            continue
        for left in highs[(highs >= right - base.longest) & (highs <= right - base.cup)]:
            rim = max(h[left], h[right])
            depth = _bowl(h, l, c, a, left, right, rim)
            if depth is None or abs(h[left] - h[right]) > max(a, 0.15 * depth):
                continue
            run_up = l[max(0, left - base.before): left]
            if len(run_up) and h[left] >= 1.2 * run_up.min() and l[right + 1: i].min() >= rim - depth / 2:
                return rim
    return None


def _saucer(h, l, c, a, i, highs, lows, base: Base) -> float | None:
    """A bowl whose right side has climbed back to the left rim, with no handle."""
    for left in highs[(highs >= i - base.longest) & (highs <= i - base.cup)]:
        if c[i - 1] >= h[left] - 3 * a and _bowl(h, l, c, a, left, i - 1, h[left]) is not None:
            return h[left]
    return None


def _shoulders(h, l, c, a, i, highs, lows, base: Base) -> float | None:
    """Three lows, the middle one clearly the deepest and the outer two alike."""
    for first in lows[(lows >= i - base.longest) & (lows <= i - base.shortest)]:
        head = first + int(np.argmin(l[first: i]))
        after = lows[(lows >= head + base.apart / 2) & (lows < i - SIDE)]
        if head - first < base.apart / 2 or not len(after):
            continue
        last = after[np.argmin(l[after])]
        if not 0.4 <= (last - head) / (head - first) <= 2.5:
            continue
        necks = h[first: head].max(), h[head + 1: last].max()
        neck, shoulder = max(necks), min(l[first], l[last])
        if (
            abs(necks[0] - necks[1]) <= 2 * SAME * a and abs(l[first] - l[last]) <= 2 * SAME * a
            and shoulder - l[head] >= 1.5 * a and min(necks) - max(l[first], l[last]) >= 2 * a
            and h[max(0, first - base.longest // 2): first + 1].max() > neck and c[first: i].max() <= neck
        ):
            return neck
    return None


def _bottoms(h, l, c, a, i, highs, lows, base: Base, count: int) -> float | None:
    """After a fall, `count` separate lows at one level with a real bounce between each."""
    for first in lows[(lows >= i - base.longest // 2) & (lows <= i - base.shortest)]:
        floor = l[first: i].min()
        touches = [first] if l[first] <= floor + SAME * a else []
        if not touches:
            continue
        for x in lows[(lows > first) & (lows < i - SIDE)]:
            if l[x] <= floor + SAME * a and x - touches[-1] >= base.apart:
                touches.append(x)
        if len(touches) != count:
            continue
        peaks = [h[x: y].max() for x, y in zip(touches, touches[1:])]
        neck = max(peaks)
        if (
            neck - floor >= 4 * a and min(peaks) - floor >= 0.6 * (neck - floor) and c[first: i].max() <= neck
            and h[max(0, first - base.longest // 2): first].max(initial=0) > neck
        ):
            return neck
    return None


def _wedge(h, l, c, a, i, highs, lows, base: Base) -> tuple[float, float] | None:
    """Two falling lines that close in on each other."""
    for up, rise_top, rise_bottom in closing_lines(h, l, c, a, i, highs, lows, Shape(base.shortest, base.longest // 2, 0, 0)):
        if rise_top < -a and rise_bottom < -a:
            return up
    return None


def judge(h, l, c, atr, ratio, i: int, swing, base: Base) -> Found | None:
    """What candle i shows. `ratio` is its volume against normal."""
    a = atr[i - 1]
    if i < base.shortest or not a > 0:
        return None
    args = (h, l, c, a, i, *swing, base)
    finders = (_cup, _shoulders, lambda *x: _bottoms(*x, 3), lambda *x: _bottoms(*x, 2), _saucer, _wedge)
    for name, find in zip(GROUP, finders):
        line = find(*args)
        if line is not None:
            hit = status_at(name, line if name == "Falling wedge" else (0.0, line), c, a, ratio, i, near=2)
            if hit:
                return hit
    return None
