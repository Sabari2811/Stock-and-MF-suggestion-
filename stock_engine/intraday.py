"""15-minute breakouts, from INDstocks candles (NSE's MCP has no intraday data).

Needs an INDstocks API token in INDSTOCKS_TOKEN; without one this category is skipped.
"""
from __future__ import annotations

import io
import os
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from stock_engine.nse_mcp import NseClient

URL = "https://api.indstocks.com"
SESSIONS = 5  # the breakout must clear the high of this many earlier sessions
VOLUME = 2.0  # and trade this many times the usual volume for that time of day


def breakout(candles: pd.DataFrame) -> dict | None:
    """The first 15-minute close of the last session above the earlier sessions' high, on
    heavy volume, provided the session also ended above that level."""
    days = candles.index.normalize()
    sessions = days.unique()
    if len(sessions) < SESSIONS:  # a holiday week can be one session short of six
        return None
    last = candles[days == sessions[-1]]
    before = candles[(days < sessions[-1]) & (days >= sessions[-min(SESSIONS + 1, len(sessions))])]
    level = before["high"].max()
    usual = before.groupby(before.index.time)["volume"].mean()
    ratio = last["volume"] / usual.reindex(last.index.time).to_numpy()
    hits = last[(last["close"] > level) & (ratio >= VOLUME)]
    if hits.empty or last["close"].iloc[-1] <= level:
        return None
    at = hits.index[0]
    return {"level": float(level), "time": at.strftime("%H:%M"), "volume_ratio": round(float(ratio[at]), 1)}


def scan(symbols: list[str], day: pd.Timestamp, log=print) -> dict[str, dict] | None:
    token = os.environ.get("INDSTOCKS_TOKEN")
    if not token:
        log("15-minute breakouts skipped: INDSTOCKS_TOKEN is not set")
        return None
    session = requests.Session()
    session.headers["Authorization"] = token
    listing = session.get(f"{URL}/market/instruments", params={"source": "equity"}, timeout=60)
    listing.raise_for_status()
    table = pd.read_csv(io.StringIO(listing.text), low_memory=False)
    table = table[(table["EXCH"] == "NSE") & (table["SERIES"] == "EQ")]
    codes = dict(zip(table["TRADING_SYMBOL"], "NSE_" + table["SECURITY_ID"].astype(str)))
    end = pd.Timestamp(day.date(), tz="Asia/Kolkata") + pd.Timedelta(days=1)
    pace = NseClient(max_per_second=4)._pace  # faster than this draws HTTP 429
    failed, behind = [], []

    def fetch(symbol):
        params = {"scrip-codes": codes[symbol], "end_time": int(end.timestamp() * 1000),
                  "start_time": int((end - pd.Timedelta(days=7)).timestamp() * 1000)}
        for attempt in range(4):
            pace()
            r = session.get(f"{URL}/market/historical/15minute", params=params, timeout=30)
            if r.status_code == 200:
                rows = ((r.json().get("data") or {}).get(codes[symbol]) or {}).get("candles") or []
                if not rows:
                    return symbol, None
                f = pd.DataFrame(rows).rename(columns={"h": "high", "c": "close", "v": "volume"})
                f.index = pd.to_datetime(f["ts"], unit="s", utc=True).dt.tz_convert("Asia/Kolkata")
                f = f[~f.index.duplicated()].sort_index()  # some candles are sent twice
                if f.index[-1].date() != day.date():
                    behind.append(symbol)
                    return symbol, None
                return symbol, breakout(f)
            if r.status_code in (401, 403):
                raise RuntimeError("INDstocks rejected the token")
            time.sleep(2 ** attempt)
        failed.append(symbol)
        return symbol, None

    with ThreadPoolExecutor(4) as pool:
        found = {s: hit for s, hit in pool.map(fetch, [s for s in symbols if s in codes]) if hit}
    if failed:
        log(f"No 15-minute candles for {len(failed)} stocks: {', '.join(failed[:10])}")
    if behind:  # INDstocks drops some of the day's candles for a while after midnight
        log(f"Check: {len(behind)} stocks have no 15-minute candles for {day.date()}, so this list is incomplete")
    return found
