"""Company accounts from Yahoo Finance: profit, equity, debt, cash flow and share count.

NSE's MCP and IND Money give none of these. This is Yahoo's unofficial public feed: about
four annual reports per company, free, with no promise that it stays available.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

URL = "https://query1.finance.yahoo.com"
FIELDS = {
    "annualNetIncomeCommonStockholders": "profit",
    "trailingNetIncomeCommonStockholders": "profit_ttm",
    "quarterlyNetIncomeCommonStockholders": "profit_quarter",
    "annualStockholdersEquity": "equity",
    "annualTotalDebt": "debt",
    "annualOperatingCashFlow": "cash_flow",
    "annualOrdinarySharesNumber": "shares",  # already restated by Yahoo for later splits
    "annualCurrentAssets": "current_assets",  # banks and lenders do not report this
}


def _get(path: str, params: dict) -> dict:
    for attempt in range(4):
        try:
            r = requests.get(URL + path, params=params, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
        except requests.RequestException:
            r = None
        if r is not None and r.status_code in (200, 404):
            return r.json()
        time.sleep(2 ** (attempt + 1))
    raise RuntimeError(f"Yahoo Finance is not answering ({path})")


def dollar_rate() -> pd.Series:
    """Rupees per dollar by month; Infosys and a few others report in dollars."""
    chart = _get("/v8/finance/chart/INR=X", {"range": "10y", "interval": "1mo"})["chart"]["result"][0]
    rate = pd.Series(chart["indicators"]["quote"][0]["close"], index=pd.to_datetime(chart["timestamp"], unit="s"))
    return rate.dropna()


def parse(symbol: str, reply: dict, usd: pd.Series) -> list[tuple]:
    rows = []
    for series in reply["timeseries"].get("result") or []:
        name = series["meta"]["type"][0]
        for v in series.get(name) or []:
            if not v:
                continue
            value, currency = v["reportedValue"]["raw"], v.get("currencyCode", "INR")
            if FIELDS[name] != "shares":
                if currency not in ("INR", "USD"):
                    continue
                if currency == "USD":
                    value *= float(usd.asof(pd.Timestamp(v["asOfDate"])))
            rows.append((symbol, FIELDS[name], v["asOfDate"], float(value)))
    return rows


def update(store, symbols: list[str], today: str, log=print) -> None:
    """Refresh accounts older than a week. Funds simply have none."""
    week_ago = (pd.Timestamp(today) - pd.Timedelta(days=7)).date().isoformat()
    stale = [s for s in symbols if (store.coverage(f"accounts:{s}") or ("", ""))[1] < week_ago]
    log(f"Updating company accounts for {len(stale)} stocks")
    if not stale:
        return
    usd = dollar_rate()

    def fetch(symbol):
        reply = _get(
            f"/ws/fundamentals-timeseries/v1/finance/timeseries/{symbol}.NS",
            {"type": ",".join(FIELDS), "period1": 1577836800, "period2": int(time.time())},
        )
        return symbol, parse(symbol, reply, usd)

    with ThreadPoolExecutor(3) as pool:
        for symbol, rows in pool.map(fetch, stale):
            store.save_accounts(symbol, rows, today)
