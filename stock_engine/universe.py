"""Which stocks could be considered on a given day, using only what was known then."""
from __future__ import annotations

import re

import pandas as pd

MIN_WEEKS = 3  # weekly appearances among the 50 most-traded stocks...
WINDOW = pd.Timedelta(days=364)  # ...within the past year

# NSE's lists carry no instrument type, so funds are recognised by how they are named.
FUND = re.compile(r"BEES$|ETF$|^LIQUID|SILV|^(?:HDFC|TATA|SBI|AXIS|KOTAK|UTI|LIC)?GOLD\d?$|CASE$")


def membership(leaders: pd.DataFrame) -> dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]]:
    """Spans of dates during which each stock belongs to the tradable universe.

    A stock joins on its third weekly appearance in the top 50 by traded value and
    leaves when fewer than three appearances remain in the trailing year.
    """
    out = {}
    leaders = leaders[~leaders["symbol"].str.contains(FUND)]
    for symbol, group in leaders.groupby("symbol"):
        days = sorted(group["date"].unique())
        spans: list[tuple[pd.Timestamp, pd.Timestamp]] = []
        for oldest, newest in zip(days, days[MIN_WEEKS - 1:]):
            joined, left = pd.Timestamp(newest), pd.Timestamp(oldest) + WINDOW
            if left < joined:
                continue
            if spans and joined <= spans[-1][1]:
                spans[-1] = (spans[-1][0], left)
            else:
                spans.append((joined, left))
        if spans:
            out[symbol] = spans
    return out


def member_mask(leaders: pd.DataFrame, dates: pd.DatetimeIndex, symbols) -> pd.DataFrame:
    """True where a stock was in the universe at that day's close."""
    mask = pd.DataFrame(False, index=dates, columns=list(symbols))
    for symbol, spans in membership(leaders).items():
        if symbol in mask.columns:
            for joined, left in spans:
                mask.loc[(dates >= joined) & (dates <= left), symbol] = True
    return mask
