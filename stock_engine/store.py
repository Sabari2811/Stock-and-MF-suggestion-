"""Local SQLite copy of NSE end-of-day data, filled incrementally from the MCP."""
from __future__ import annotations

import sqlite3
import string
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from stock_engine import universe
from stock_engine.nse_mcp import BHAVCOPY, MARKET, NseClient, NseError

BENCHMARK = "NIFTYBEES"  # NIFTY 50 ETF: the MCP's own index history only starts in Oct 2024
WARMUP_DAYS = 410  # calendar days of history a stock needs before it can be scored
HOLD_DAYS = 60  # kept after a stock leaves the universe, so open positions can be exited

SCHEMA = """
CREATE TABLE IF NOT EXISTS bars(
  symbol TEXT, date TEXT, series TEXT, open REAL, high REAL, low REAL, close REAL,
  prev_close REAL, volume REAL, value REAL, PRIMARY KEY(symbol, date));
CREATE TABLE IF NOT EXISTS actions(
  symbol TEXT, ex_date TEXT, type TEXT, purpose TEXT, factor REAL,
  PRIMARY KEY(symbol, ex_date, purpose));
CREATE TABLE IF NOT EXISTS leaders(
  date TEXT, symbol TEXT, value REAL, PRIMARY KEY(date, symbol));
CREATE TABLE IF NOT EXISTS accounts(
  symbol TEXT, field TEXT, date TEXT, value REAL, PRIMARY KEY(symbol, field, date));
CREATE TABLE IF NOT EXISTS deals(
  kind TEXT, date TEXT, symbol TEXT, name TEXT, client TEXT, side TEXT, quantity REAL, price REAL);
-- Everything between `first` and `last` has been downloaded for that key.
CREATE TABLE IF NOT EXISTS coverage(key TEXT PRIMARY KEY, first TEXT, last TEXT);
"""


class Store:
    def __init__(self, path: str | Path = "data/nse.sqlite"):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.executescript(SCHEMA)

    def coverage(self, key: str) -> tuple[str, str] | None:
        return self.db.execute("SELECT first, last FROM coverage WHERE key=?", (key,)).fetchone()

    def _cover(self, key: str, first: str, last: str) -> None:
        old = self.coverage(key)
        if old:
            first, last = min(first, old[0]), max(last, old[1])
        self.db.execute("INSERT OR REPLACE INTO coverage VALUES(?,?,?)", (key, first, last))

    # Writes ---------------------------------------------------------------
    def save_bars(self, symbol: str, rows: list[dict], first: str, last: str) -> None:
        # A symbol can print in more than one series on a day; keep the most traded.
        ordered = sorted(rows, key=lambda r: r["totalTradedValue"] or 0)
        with self.db:
            self.db.executemany(
                "INSERT OR REPLACE INTO bars VALUES(?,?,?,?,?,?,?,?,?,?)",
                [
                    (symbol, r["date"], r["series"], r["open"], r["high"], r["low"], r["close"],
                     r["prevClose"], r["volume"], r["totalTradedValue"])
                    for r in ordered
                ],
            )
            self._cover(f"bars:{symbol}", first, last)

    def save_actions(self, symbol: str, rows: list[dict], first: str, last: str) -> None:
        with self.db:
            self.db.executemany(
                "INSERT OR REPLACE INTO actions VALUES(?,?,?,?,?)",
                [(symbol, r["exDate"], r["actionType"], r["purpose"], r["adjustmentFactor"]) for r in rows],
            )
            self._cover(f"actions:{symbol}", first, last)

    def save_leaders(self, day: str, rows: list[dict]) -> None:
        with self.db:
            self.db.executemany(
                "INSERT OR REPLACE INTO leaders VALUES(?,?,?)",
                [(day, r["symbol"], r["traded_value"]) for r in rows if r["series"] in ("EQ", "BE")],
            )

    def save_accounts(self, symbol: str, rows: list[tuple], day: str) -> None:
        with self.db:
            self.db.executemany("INSERT OR REPLACE INTO accounts VALUES(?,?,?,?)", rows)
            self._cover(f"accounts:{symbol}", day, day)

    def save_deals(self, kind: str, rows: list[tuple]) -> None:
        """Replaces each day in full: one client can have several identical-looking deals."""
        with self.db:
            for day in {r[0] for r in rows}:
                self.db.execute("DELETE FROM deals WHERE kind=? AND date=?", (kind, day))
            self.db.executemany("INSERT INTO deals VALUES(?,?,?,?,?,?,?,?)", [(kind, *r) for r in rows])

    # Reads ----------------------------------------------------------------
    def bars(self) -> pd.DataFrame:
        """Share prices only. For some days NSE's history returns a company's bond (NTPC in
        2022-24) or its block-deal window in place of the share; those days are left out."""
        return pd.read_sql(
            "SELECT * FROM bars WHERE series IN ('EQ', 'BE', 'BZ') ORDER BY symbol, date",
            self.db, parse_dates=["date"],
        )

    def actions(self) -> pd.DataFrame:
        return pd.read_sql("SELECT * FROM actions ORDER BY symbol, ex_date", self.db, parse_dates=["ex_date"])

    def accounts(self) -> pd.DataFrame:
        return pd.read_sql("SELECT * FROM accounts ORDER BY symbol, field, date", self.db, parse_dates=["date"])

    def deals(self) -> pd.DataFrame:
        return pd.read_sql("SELECT * FROM deals", self.db, parse_dates=["date"])

    def leaders(self) -> pd.DataFrame:
        return pd.read_sql("SELECT * FROM leaders ORDER BY date", self.db, parse_dates=["date"])


def _chunks(start: date, end: date, days: int) -> list[date]:
    """End dates of back-to-back windows of `days` that cover start..end."""
    ends = []
    while end >= start:
        ends.append(end)
        end -= timedelta(days=days)
    return ends


def needed_windows(leaders: pd.DataFrame, start: date, end: date) -> dict[str, tuple[date, date]]:
    """Per stock, the dates worth downloading: its time in the universe, plus the
    history the indicators need before it and the holding period after it."""
    windows = {BENCHMARK: (start, end)}
    for symbol, spans in universe.membership(leaders).items():
        first = (spans[0][0] - pd.Timedelta(days=WARMUP_DAYS)).date()
        last = (spans[-1][1] + pd.Timedelta(days=HOLD_DAYS)).date()
        windows[symbol] = (max(start, first), min(end, last))
    return windows


def _history(client: NseClient, symbol: str, since: date, until: date) -> list[dict]:
    rows = []
    for chunk_end in _chunks(since, until, 88):
        reply = client.call(
            BHAVCOPY, "get_stock_history", symbol=symbol, months=3, endDate=chunk_end.isoformat()
        )
        error = reply.get("error", "")
        if error.startswith(("Symbol not found", "No data")):
            continue  # not listed (or not yet under this name) in this window
        if error:
            raise NseError(f"Prices for {symbol}: {error}")
        rows += [r for r in reply["data"] if since.isoformat() <= r["date"] <= until.isoformat()]
    return rows


def active_today(client: NseClient) -> list[str]:
    """Every NSE share that traded at least Rs 12.5 crore in the latest session: half the
    liquidity floor, which is then applied to the 60-day median."""
    symbols = []
    for prefix in string.ascii_uppercase + string.digits:  # one call returns at most 500
        reply = client.call(MARKET, "cm_get_equity_stocks", limit=500, symbolFilter=prefix)
        rows = next(v for v in reply.values() if isinstance(v, list))
        symbols += [r["symbol"] for r in rows if r["series"] == "EQ" and (r["value"] or 0) >= 12.5]
    return symbols


def usually_active(store: Store, end: date) -> list[str]:
    """Saved shares that pass the same Rs 12.5 crore bar on a typical recent day. Without them, a
    liquid stock would get no price, and so leave every list, on one quiet day."""
    bars = store.bars()
    bars = bars[bars["date"] >= pd.Timestamp(end - timedelta(days=100))]
    typical = bars.groupby("symbol").tail(60).groupby("symbol")["value"].median()
    return list(typical.index[typical >= 12.5e7])


def update(store: Store, client: NseClient, start: date, end: date, log=print) -> list[str]:
    """Download whatever is missing between start and end. Returns the stocks covered."""
    # 1. Weekly lists of the 50 most-traded stocks. These define, without hindsight,
    #    which stocks the engine was allowed to consider at each point in the past.
    weeks = {date.fromisoformat(d).isocalendar()[:2]
             for (d,) in store.db.execute("SELECT DISTINCT date FROM leaders")}
    days = [d.date() for d in pd.date_range(start, end, freq="W-WED")]
    for day in [d for d in days if d.isocalendar()[:2] not in weeks]:
        reply = client.call(BHAVCOPY, "get_top_by_volume", date=day.isoformat(), n=50, sortBy="value")
        store.save_leaders(reply["date"], reply["stocks"])
    windows = needed_windows(store.leaders(), start, end)
    recent = end - timedelta(days=WARMUP_DAYS)
    for symbol in sorted({*active_today(client), *usually_active(store, end)}):
        first, last = windows.get(symbol, (recent, end))
        windows[symbol] = (min(first, recent), end)

    # 2. Prices, at most 3 months per request.
    jobs = []
    for symbol, (first, last) in windows.items():
        cov = store.coverage(f"bars:{symbol}")
        if cov is None or cov[0] > first.isoformat():
            jobs.append((symbol, first, last))
        elif cov[1] < last.isoformat() or last == end:
            # Re-read the last few days: a bar saved during the session was not final.
            since = min(date.fromisoformat(cov[1]), last) - timedelta(days=5)
            jobs.append((symbol, since, last))
    log(f"Updating prices for {len(jobs)} stocks")
    with ThreadPoolExecutor(6) as pool:
        results = pool.map(lambda job: (*job, _history(client, *job)), jobs)
        for done, (symbol, first, last, rows) in enumerate(results, 1):
            store.save_bars(symbol, rows, first.isoformat(), last.isoformat())
            if done % 50 == 0:
                log(f"  {done}/{len(jobs)}")

    # 3. Splits, bonuses and demergers, re-read once a day.
    def fetch_actions(symbol):
        reply = client.call(
            BHAVCOPY, "get_corporate_actions",
            symbol=symbol, fromDate=start.isoformat(), toDate=end.isoformat(),
        )
        if reply.get("error"):
            raise NseError(f"Corporate actions for {symbol}: {reply['error']}")
        if reply.get("warning"):
            log(f"  {symbol}: {reply['warning']}")
        return symbol, reply["actions"]

    stale = [s for s in windows if (store.coverage(f"actions:{s}") or ("", ""))[1] < end.isoformat()]
    log(f"Updating corporate actions for {len(stale)} stocks")
    with ThreadPoolExecutor(6) as pool:
        for symbol, rows in pool.map(fetch_actions, stale):
            store.save_actions(symbol, rows, start.isoformat(), end.isoformat())
    log("Prices are up to date")
    return list(windows)
