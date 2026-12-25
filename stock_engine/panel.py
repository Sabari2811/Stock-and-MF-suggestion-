"""Turn raw NSE prices into clean, adjusted date x stock tables."""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from stock_engine.store import BENCHMARK, Store
from stock_engine.universe import member_mask

FIELDS = ["open", "high", "low", "close", "volume", "value"]
# NSE's action list misses some events (HEG's 2024 split). No share here has opened this far
# down on news alone, so treat it as one, and say so.
UNLISTED_ACTION_GAP = 0.70


@dataclass
class Panel:
    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    volume: pd.DataFrame
    value: pd.DataFrame  # rupees traded; never adjusted
    member: pd.DataFrame
    benchmark: pd.Series
    sound: pd.DataFrame  # False only where the latest known accounts show a loss
    facts: dict[str, pd.DataFrame] = field(default_factory=dict)  # company accounts, see `company_facts`
    renamed: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    tested: pd.DataFrame | None = None  # `member` as the backtests see it, when the whole market is open


def find_renames(bars: pd.DataFrame) -> dict[str, str]:
    """Map old symbol -> new symbol (e.g. ZOMATO -> ETERNAL).

    NSE history stops under the old name and restarts under the new one. The new
    name's first "previous close" is exactly the old name's last close.
    """
    groups = bars.groupby("symbol")
    first, last = groups.first(), groups.last()
    market_end = bars["date"].max()
    renames = {}
    for old, row in last[last["date"] < market_end].iterrows():
        gap = first["date"] - row["date"]
        match = first[
            (gap > pd.Timedelta(0)) & (gap <= pd.Timedelta(days=7)) & (first["prev_close"] == row["close"])
        ]
        if len(match) == 1:
            renames[old] = match.index[0]
    return renames


def _final_name(symbol: str, renames: dict[str, str]) -> str:
    while symbol in renames:
        symbol = renames[symbol]
    return symbol


def adjust(bars: pd.DataFrame, actions: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Back-adjust one row-per-day price table for splits, bonuses and demergers."""
    bars = bars.sort_values(["symbol", "date"]).reset_index(drop=True)
    factor = pd.Series(1.0, index=bars.index)
    # Not NSE's own prev_close: after a mixed-up day it can belong to a bond.
    gaps = bars["open"] / bars.groupby("symbol")["close"].shift(1)
    # A price drop across a hole in the history (when the stock was not followed) means nothing.
    continuous = bars.groupby("symbol")["date"].diff() <= pd.Timedelta(days=30)
    warnings = []
    by_symbol = dict(tuple(actions.groupby("symbol")))
    for symbol, g in bars.groupby("symbol"):
        explained = set()
        acts = by_symbol.get(symbol, actions.iloc[:0])
        for ex_date, same_day in acts.groupby("ex_date"):  # a split and a bonus can share a day
            on_or_after = g.index[g["date"] >= ex_date]
            if on_or_after.empty or on_or_after[0] == g.index[0]:
                continue  # outside the downloaded history
            ex = on_or_after[0]
            ratio = same_day["factor"].prod()
            if same_day["purpose"].str.contains("demerger", case=False).any():
                # NSE gives no ratio; a special pre-open session finds the ex-demerger price.
                ratio = min(gaps[ex], 1.0)
            if ratio == 1.0:
                continue
            if not 0.75 < gaps[ex] / ratio < 1.33:
                purposes = " + ".join(same_day["purpose"])
                warnings.append(f"{symbol} {ex_date:%Y-%m-%d}: {purposes} does not match the price move, not applied")
                continue
            explained.add(ex)
            factor.loc[g.index[0]: ex - 1] *= ratio
        for i in g.index[gaps[g.index] < UNLISTED_ACTION_GAP]:
            if i not in explained and continuous[i]:
                factor.loc[g.index[0]: i - 1] *= gaps[i]
                warnings.append(
                    f"{symbol} {bars.at[i, 'date']:%Y-%m-%d}: opened {gaps[i] - 1:.0%} with no listed corporate"
                    " action; treated as a split or demerger"
                )
    for col in ("open", "high", "low", "close"):
        bars[col] *= factor
    bars["volume"] /= factor
    return bars, warnings


def fill_short_gaps(wide: dict[str, pd.DataFrame], limit: int = 5) -> None:
    """Carry prices over a few missing sessions so averages survive. `open` stays blank,
    which is how the backtest knows that nothing could be traded that day."""
    filled = wide["close"].ffill(limit=limit)
    for f in ("high", "low", "close"):
        wide[f] = wide[f].fillna(filled)
    for f in ("volume", "value"):
        wide[f] = wide[f].ffill(limit=limit)


REPORTING_LAG = {"annual": pd.Timedelta(days=75), "quarter": pd.Timedelta(days=50)}  # SEBI allows 60 and 45


def company_facts(accounts: pd.DataFrame, close: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Accounts as an investor could have known them on each date, with ratios at that day's price."""
    dates, symbols = close.index, close.columns

    def known(field: str, lag: str, back: int = 0, table: pd.DataFrame = accounts) -> pd.DataFrame:
        rows = table[table["field"] == field].sort_values(["symbol", "date"])
        rows = rows.assign(value=rows.groupby("symbol")["value"].shift(back), at=rows["date"] + REPORTING_LAG[lag])
        wide = rows.pivot(index="at", columns="symbol", values="value")
        return wide.reindex(wide.index.union(dates)).ffill().reindex(index=dates, columns=symbols)

    # Period end of the newest annual and 12-month figures, to tell which is fresher.
    ends = accounts.assign(value=accounts["date"].map(pd.Timestamp.toordinal).astype(float))

    annual, rolling = known("profit", "annual"), known("profit_ttm", "quarter")
    fresher = known("profit_ttm", "quarter", table=ends) > known("profit", "annual", table=ends).fillna(0)
    latest = rolling.where(fresher, annual)
    previous = annual.where(fresher, known("profit", "annual", back=1))
    # A one-off gain can make a stock look cheap: count at most 1.5x the earlier year's profit.
    earnings = latest.where(~(latest > 1.5 * previous), 1.5 * previous.clip(lower=0))
    # An IPO adds shares and equity, so accounts older than the listing cannot value the company.
    listed = close.apply(pd.Series.first_valid_index).map(lambda d: d.toordinal(), na_action="ignore")
    since_listing = known("shares", "annual", table=ends).ge(listed, axis=1)
    equity = known("equity", "annual")
    equity = equity.where((equity > 0) & since_listing)
    market_cap = known("shares", "annual").where(since_listing) * close
    has_current_assets = close.columns.isin(accounts.loc[accounts["field"] == "current_assets", "symbol"])
    return {
        "latest_profit": latest, "previous_profit": previous, "earnings": earnings,
        "market_cap": market_cap, "pe": (market_cap / earnings).where(earnings > 0),
        "price_to_book": market_cap / equity, "roe": earnings / equity,
        "debt_to_equity": known("debt", "annual") / equity, "cash_flow": known("cash_flow", "annual"),
        "lender": pd.DataFrame([~has_current_assets] * len(dates), index=dates, columns=symbols),
    }


def forget_demerged(facts: dict[str, pd.DataFrame], actions: pd.DataFrame) -> None:
    """Blank a company's ratios after a demerger until accounts cover a full year without the
    business that left; before that, its price is new but its profit is still the old group's."""
    demergers = actions[actions["purpose"].str.contains("demerger", case=False)]
    for a in demergers[demergers["symbol"].isin(facts["pe"].columns)].itertuples():
        until = a.ex_date + pd.Timedelta(days=365) + REPORTING_LAG["annual"]
        for name, table in facts.items():
            if name not in ("lender", "market_cap"):
                table.loc[a.ex_date: until, a.symbol] = float("nan")


def build(store: Store, whole_market: bool = False) -> Panel:
    """`whole_market` opens the universe to every stock with prices, for today's ideas. Backtests
    must leave it off: which small stocks are liquid today was not known in the past."""
    accounts = store.accounts()
    bars, actions, leaders = store.bars(), store.actions(), store.leaders()
    if bars.empty:
        raise SystemExit("No price data yet. Run: python -m stock_engine update")
    renames = find_renames(bars)
    for frame in (bars, actions, leaders):
        frame["symbol"] = frame["symbol"].map(lambda s: _final_name(s, renames))
    actions = actions.drop_duplicates(["symbol", "ex_date", "purpose"])
    bars, warnings = adjust(bars, actions)
    wide = {f: bars.pivot(index="date", columns="symbol", values=f) for f in FIELDS}
    benchmark = wide["close"][BENCHMARK].dropna()
    # The benchmark ETF trades every session, so its dates are the calendar.
    wide = {f: w.reindex(benchmark.index).drop(columns=BENCHMARK) for f, w in wide.items()}
    fill_short_gaps(wide)
    member = tested = member_mask(leaders, benchmark.index, wide["close"].columns)
    accounts["symbol"] = accounts["symbol"].map(lambda s: _final_name(s, renames))
    accounts = accounts.drop_duplicates(["symbol", "field", "date"], keep="last")
    if whole_market:
        # Funds have no share count in Yahoo's accounts, which is how they are kept out.
        companies = member.columns.isin(accounts.loc[accounts["field"] == "shares", "symbol"])
        member = member | (wide["open"].notna() & companies)
    facts = company_facts(accounts, wide["close"])
    sound = ~(facts["latest_profit"] <= 0)
    forget_demerged(facts, actions)
    return Panel(**wide, member=member, benchmark=benchmark, facts=facts, sound=sound,
                 renamed={old: _final_name(old, renames) for old in renames}, warnings=warnings, tested=tested)
