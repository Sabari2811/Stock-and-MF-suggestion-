"""The company checks a research analyst would start with, for one stock on the last day."""
from __future__ import annotations

import pandas as pd

from stock_engine.panel import REPORTING_LAG, Panel
from stock_engine.strategies import liquid


def _number(x, digits=1):
    return None if pd.isna(x) else round(float(x), digits)


def typical_pe(p: Panel) -> dict[bool, float]:
    """Median P/E of profitable, liquid lenders (True) and other companies (False)."""
    pe, lender = p.facts["pe"].iloc[-1], p.facts["lender"].iloc[-1]
    pool = pe[liquid(p).iloc[-1]]
    return {kind: float(pool[lender == kind].median()) for kind in (True, False)}


def quarter_growth(quarters: pd.Series) -> float | None:
    """Latest quarter's profit against the same quarter a year earlier, in percent."""
    if quarters.empty:
        return None
    end = quarters.index[-1]
    before = quarters[(quarters.index > end - pd.Timedelta(days=380)) & (quarters.index < end - pd.Timedelta(days=350))]
    if before.empty or before.iloc[0] <= 0:
        return None
    return 100 * (quarters.iloc[-1] / before.iloc[0] - 1)


def known_demerger(actions: pd.DataFrame, symbol: str, day: pd.Timestamp) -> str | None:
    """Date of a demerger recent enough that the accounts still describe the old group."""
    mine = actions[(actions["symbol"] == symbol) & actions["purpose"].str.contains("demerger", case=False)
                   & (actions["ex_date"] > day - pd.Timedelta(days=365) - REPORTING_LAG["annual"]) & (actions["ex_date"] <= day)]
    return None if mine.empty else f"{mine['ex_date'].max():%d %b %Y}"


def review(p: Panel, symbol: str, typical: dict[bool, float], accounts: pd.DataFrame, actions: pd.DataFrame) -> dict:
    f = {k: v[symbol].iloc[-1] for k, v in p.facts.items()}
    lender = bool(f["lender"])
    mine = accounts[(accounts["symbol"] == symbol) & (accounts["field"] == "profit_quarter")]
    growth = quarter_growth(mine.set_index("date")["value"].sort_index())
    c, day = p.close[symbol], p.close.index[-1]

    def check(value, passed):
        return None if pd.isna(value) else bool(passed)

    checks = {
        "Yearly profit is not falling": check(f["previous_profit"], f["latest_profit"] >= f["previous_profit"]),
        "Latest quarter's profit is up on a year ago": check(growth, (growth or 0) > 0),
        f"Return on equity is at least {12 if lender else 15}%": check(f["roe"], f["roe"] >= (0.12 if lender else 0.15)),
        "Price is above its 200-day average": bool(c.iloc[-1] > c.iloc[-200:].mean()),
        "P/E is below the typical " + ("lender" if lender else "company"):
            False if f["earnings"] <= 0 else check(f["pe"], f["pe"] < typical[lender]),
    }
    if not lender:  # borrowing and lending is what a bank does, so these say little about one
        checks["Debt is no more than equity"] = check(f["debt_to_equity"], f["debt_to_equity"] <= 1)
        checks["The business generates cash"] = check(f["cash_flow"], f["cash_flow"] > 0)
    checks = {k: v for k, v in checks.items() if v is not None}
    demerged = known_demerger(actions, symbol, day)
    recent = actions[(actions["symbol"] == symbol) & actions["type"].isin(["SPLIT", "BONUS"])
                     & (actions["ex_date"] > day - pd.Timedelta(days=365)) & (actions["ex_date"] <= day)]
    return {
        "lender": lender, "checks": checks, "passed": sum(checks.values()), "of": len(checks),
        "pe": _number(f["pe"]), "typical_pe": _number(typical[lender]), "price_to_book": _number(f["price_to_book"]),
        "return_on_equity_pct": _number(100 * f["roe"], 0), "market_cap_crore": _number(f["market_cap"] / 1e7, 0),
        "newly_listed": bool(pd.isna(f["market_cap"]) and pd.notna(f["latest_profit"])),
        "debt_to_equity": None if lender else _number(f["debt_to_equity"], 2),
        "quarter_profit_growth_pct": _number(growth if growth is not None else float("nan"), 0),
        "demerged_on": demerged,
        "split_or_bonus": [f"{a.purpose} ({a.ex_date:%d %b %Y})" for a in recent.itertuples()],
    }
