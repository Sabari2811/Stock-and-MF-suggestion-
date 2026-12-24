"""Bulk and block deals, from the files NSE publishes each evening.

A bulk deal is one client trading over 0.5% of a company's shares in a day; a block deal is a
large negotiated trade. Each file holds one day only, so history builds up from daily updates.
"""
from __future__ import annotations

import io

import pandas as pd
import requests

URL = "https://archives.nseindia.com/content/equities/{}.csv"
COLUMNS = ["Date", "Symbol", "Security Name", "Client Name", "Buy/Sell", "Quantity Traded", "Trade Price / Wght. Avg. Price"]
MIN_CRORE = 10  # smaller net positions are mostly day traders
SESSIONS = 5


def parse(text: str) -> list[tuple]:
    f = pd.read_csv(io.StringIO(text))
    f.columns = f.columns.str.strip()
    if list(f.columns[:7]) != COLUMNS:
        raise ValueError(f"NSE changed the deals file: {list(f.columns)}")
    f = f[f["Buy/Sell"].isin(["BUY", "SELL"])]  # a day without deals says "NO RECORDS"
    number = lambda c: pd.to_numeric(f[c].astype(str).str.replace(",", "")).astype(float)
    days = pd.to_datetime(f["Date"], format="%d-%b-%Y").dt.strftime("%Y-%m-%d")
    return list(zip(days, f["Symbol"], f["Security Name"], f["Client Name"].astype(str).str.split().str.join(" "),
                    f["Buy/Sell"], number(COLUMNS[5]), number(COLUMNS[6])))


def update(store, log=print) -> None:
    for kind in ("bulk", "block"):
        try:
            reply = requests.get(URL.format(kind), timeout=30)
            reply.raise_for_status()
            rows = parse(reply.text)
        except (requests.RequestException, ValueError) as e:
            log(f"Large deals ({kind}) skipped: {e}")  # prices matter more than this extra
            continue
        store.save_deals(kind, rows)
        log(f"{len(rows)} {kind} deals" + (f" for {rows[0][0]}" if rows else ""))


def is_transfer(buyers: pd.Series, clients: pd.Series) -> bool:
    """Whether every big buyer matches a seller of the same first name and size, such as one
    fund house moving shares between two of its funds."""
    def matched(name, crore):
        same_name = clients.index.str.split().str[0] == name.split()[0]
        return bool((same_name & (abs(clients + crore) <= 0.02 * crore)).any())
    return all(matched(name, crore) for name, crore in buyers.items())


def big_buyers(deals: pd.DataFrame, sessions: pd.DatetimeIndex) -> list[dict]:
    """Stocks with a client who bought at least Rs 10 crore more than they sold over the last
    few sessions, largest first."""
    recent = deals[deals["date"].isin(sessions[-SESSIONS:])]
    signed = recent["quantity"] * recent["price"] / 1e7 * recent["side"].map({"BUY": 1, "SELL": -1})
    net = signed.groupby([recent["symbol"], recent["client"]]).sum()
    out = []
    for symbol, clients in net.groupby(level="symbol"):
        clients = clients.droplevel("symbol").sort_values()
        rows = lambda part: [{"client": c, "crore": round(abs(v), 1)} for c, v in part.items()]
        buyers = clients[clients >= MIN_CRORE][::-1]
        if buyers.empty:
            continue
        mine = recent[recent["symbol"] == symbol]
        out.append({
            "symbol": symbol, "name": mine["name"].iloc[-1], "last_deal": f"{mine['date'].max():%Y-%m-%d}",
            "bought_crore": round(buyers.sum(), 1), "buyers": rows(buyers[:3]), "more_buyers": max(len(buyers) - 3, 0),
            "transfer": is_transfer(buyers, clients),
            "sellers": rows(clients[clients <= -MIN_CRORE][:3]),
        })
    return sorted(out, key=lambda d: -d["bought_crore"])
