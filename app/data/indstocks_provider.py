"""INDstocks / INDmoney market-data adapter.

Verified against the live API on 2026-12-16:

* The equity master (``/market/instruments?source=equity``) mixes shares, ETFs,
  bonds, G-secs and mutual-fund units. NSE common stock is ``SERIES == EQ``;
  BSE never uses ``EQ`` and instead uses group codes (A, B, T, X, XT, ...).
  ``SEM_EXCH_INSTRUMENT_TYPE == "ES"`` marks equity shares on both exchanges.
* Index quotes and candles need the ``NIDX_`` / ``BIDX_`` prefix, not
  ``NSE_`` / ``BSE_``. The index master calls Bank Nifty "BANK NIFTY" and
  VIX "India VIX".
* ``/market/quotes/full`` returns HTTP 200 with an ``errors`` map for codes
  that have no quote; those must be reported, not silently zeroed.
* Candle ``ts`` values are epoch seconds in UTC.
"""
from __future__ import annotations

import io
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from typing import Iterable

import pandas as pd
import requests

from app.data.errors import MalformedResponse, NoData
from app.data.http import RequestPacer, RequestStats, TTLCache, get_with_retry, json_or_raise

BASE_URL = "https://api.indstocks.com"

# The API accepts up to 1000 codes per quote call, but very long query strings
# break on some proxies/servers (the original URL-too-long failure). 200 codes
# is ~2.4 KB of query string, well under common 8 KB limits.
QUOTE_BATCH_SIZE = 200
MAX_PARALLEL_REQUESTS = 4
# Measured 2026-12-16: 8 parallel workers drew HTTP 429 on ~75% of calls;
# 4 requests/second paced ran clean. Override with INDSTOCKS_MAX_RPS.
MAX_REQUESTS_PER_SECOND = float(os.getenv("INDSTOCKS_MAX_RPS", "4"))

MASTER_TTL = 6 * 3600
UNIVERSE_TTL = 300
CANDLE_TTL = {"intraday": 60, "swing": 900}

NSE_EQUITY_SERIES = {"EQ", "BE"}
# BSE groups for listed common stock. M/MT (SME), F/G (debt), E/IF (ETFs/funds)
# are excluded because they are not liquid cash-equity names.
BSE_EQUITY_SERIES = {"A", "B", "T", "X", "XT", "Z"}
# Trade-to-trade segments: delivery only, no intraday square-off. They are
# skipped for Intraday scans and kept (flagged) for Swing.
TRADE_TO_TRADE_SERIES = {"BE", "T", "XT", "Z"}
EXCLUDED_SECTORS = {"ETF"}

# Defaults for BSE-only names (no NSE listing) to qualify for the NSE+BSE scan.
BSE_ONLY_MIN_TRADED_VALUE = 2e7  # Rs 2 crore traded today
BSE_ONLY_MIN_RANGE_PCT = 3.0  # day high-low range as % of previous close
BSE_ONLY_MIN_PRICE = 10.0

TIMEFRAMES = {
    # timeframe -> (INDstocks interval, lookback days)
    "intraday": ("15minute", 10),
    "swing": ("1day", 400),
}

INDEX_ALIASES = {
    "NIFTY 50": "NIFTY 50",
    "NIFTY BANK": "BANK NIFTY",
    "INDIA VIX": "INDIA VIX",
    "SENSEX": "SENSEX",
}

_PACER = RequestPacer(MAX_REQUESTS_PER_SECOND)
STATS = RequestStats()
_CACHE = TTLCache()


class INDStocksProvider:
    """INDstocks/INDmoney market-data adapter (read-only, no order APIs)."""

    name = "INDstocks"
    supports_sectors = True

    def __init__(self, token: str | None = None, timeout: int = 20, session: requests.Session | None = None):
        self.token = token or os.getenv("INDSTOCKS_TOKEN")
        if not self.token:
            raise RuntimeError("INDSTOCKS_TOKEN is not configured")
        self.timeout = timeout
        self.session = session or requests.Session()
        self.stats = STATS

    # ------------------------------------------------------------------ HTTP
    @property
    def headers(self) -> dict[str, str]:
        return {"Authorization": self.token, "Accept": "application/json"}

    def _get(self, path: str, params: dict | None = None) -> requests.Response:
        return get_with_retry(
            self.session,
            f"{BASE_URL}{path}",
            headers=self.headers,
            params=params,
            timeout=self.timeout,
            pacer=_PACER,
            stats=self.stats,
        )

    # --------------------------------------------------------------- masters
    def instruments(self) -> pd.DataFrame:
        cached = _CACHE.get(("master", "equity"), MASTER_TTL)
        if cached is not None:
            return cached
        response = self._get("/market/instruments", {"source": "equity"})
        try:
            df = pd.read_csv(io.BytesIO(response.content), dtype=str)
        except Exception as exc:  # pandas raises several parser errors
            raise MalformedResponse("Equity instrument master is not valid CSV") from exc
        missing = {"EXCH", "SECURITY_ID", "TRADING_SYMBOL"} - set(df.columns)
        if missing:
            raise MalformedResponse(f"Equity master missing columns: {sorted(missing)}")
        for col in df.columns:
            df[col] = df[col].fillna("").astype(str).str.strip()
        df["EXCH"] = df["EXCH"].str.upper()
        df["TRADING_SYMBOL"] = df["TRADING_SYMBOL"].str.upper()
        _CACHE.set(("master", "equity"), df)
        return df

    def index_instruments(self) -> pd.DataFrame:
        cached = _CACHE.get(("master", "index"), MASTER_TTL)
        if cached is not None:
            return cached
        response = self._get("/market/instruments", {"source": "index"})
        try:
            df = pd.read_csv(io.BytesIO(response.content), dtype=str)
        except Exception as exc:
            raise MalformedResponse("Index instrument master is not valid CSV") from exc
        if len(df.columns) < 3:
            raise MalformedResponse("Unexpected INDstocks index master format")
        df = df.iloc[:, :3].copy()
        df.columns = ["EXCH", "INDEX_NAME", "SECURITY_ID"]
        for col in df.columns:
            df[col] = df[col].fillna("").astype(str).str.strip()
        df["EXCH"] = df["EXCH"].str.upper()
        _CACHE.set(("master", "index"), df)
        return df

    def equity_master(self, exchange: str) -> pd.DataFrame:
        """Tradable common stock for one exchange, with ETFs/debt/SME removed."""
        exchange = exchange.upper()
        df = self.instruments()
        rows = df[df["EXCH"] == exchange]
        series = NSE_EQUITY_SERIES if exchange == "NSE" else BSE_EQUITY_SERIES
        if "SERIES" in rows.columns:
            rows = rows[rows["SERIES"].str.upper().isin(series)]
        if "SEM_EXCH_INSTRUMENT_TYPE" in rows.columns:
            rows = rows[~rows["SEM_EXCH_INSTRUMENT_TYPE"].str.upper().isin({"ETF", "MF", "DBT", "DEB", "GB"})]
        if "SECTOR" in rows.columns:
            rows = rows[~rows["SECTOR"].isin(EXCLUDED_SECTORS)]
        rows = rows[(rows["TRADING_SYMBOL"].str.len() > 0) & ~rows["TRADING_SYMBOL"].str.contains("NSETEST")]
        rows = rows.drop_duplicates("TRADING_SYMBOL")
        out = pd.DataFrame(
            {
                "symbol": rows["TRADING_SYMBOL"],
                "exchange": exchange,
                "security_id": rows["SECURITY_ID"],
                "code": exchange + "_" + rows["SECURITY_ID"],
                "isin": rows.get("ISIN", ""),
                "name": rows.get("SYMBOL_NAME", rows["TRADING_SYMBOL"]),
                "sector": rows.get("SECTOR", ""),
                "t2t": rows["SERIES"].str.upper().isin(TRADE_TO_TRADE_SERIES) if "SERIES" in rows else False,
            }
        )
        return out.reset_index(drop=True)

    def resolve_symbol(self, symbol: str, exchange: str = "NSE") -> str:
        """Return the scrip code for ``SYMBOL`` (or ``SYMBOL.NS`` / ``SYMBOL.BO``)."""
        base = symbol.upper()
        if base.endswith((".BO", ".BSE")):
            exchange, base = "BSE", base.rsplit(".", 1)[0]
        elif base.endswith((".NS", ".NSE")):
            exchange, base = "NSE", base.rsplit(".", 1)[0]
        lookup = _CACHE.get(("lookup",), MASTER_TTL)
        if lookup is None:
            df = self.instruments()
            lookup = {(e, s): f"{e}_{i}" for e, s, i in zip(df["EXCH"], df["TRADING_SYMBOL"], df["SECURITY_ID"])}
            _CACHE.set(("lookup",), lookup)
        code = lookup.get((exchange.upper(), base))
        if code is None:
            raise KeyError(f"Instrument not found: {exchange}:{base}")
        return code

    # ---------------------------------------------------------------- quotes
    def quote_codes(self, codes: Iterable[str]) -> tuple[dict[str, dict], dict[str, str]]:
        """Full quotes for scrip codes, batched and fetched with bounded parallelism.

        Returns ``(quotes_by_code, errors_by_code)``.
        """
        codes = list(dict.fromkeys(codes))
        batches = [codes[i : i + QUOTE_BATCH_SIZE] for i in range(0, len(codes), QUOTE_BATCH_SIZE)]

        def fetch(batch: list[str]) -> tuple[dict, dict]:
            payload = json_or_raise(self._get("/market/quotes/full", {"scrip-codes": ",".join(batch)}))
            data = payload.get("data") or {}
            errors = payload.get("errors") or {}
            if not isinstance(data, dict) or not isinstance(errors, dict):
                raise MalformedResponse("Quote payload has unexpected data/errors shape")
            err = {c: (e.get("error_code") if isinstance(e, dict) else str(e)) for c, e in errors.items()}
            for c in batch:
                if c not in data and c not in err:
                    err[c] = "MISSING_FROM_RESPONSE"
            return data, err

        quotes: dict[str, dict] = {}
        errors: dict[str, str] = {}
        if not batches:
            return quotes, errors
        with ThreadPoolExecutor(max_workers=min(MAX_PARALLEL_REQUESTS, len(batches))) as pool:
            for data, err in pool.map(fetch, batches):
                quotes.update(data)
                errors.update(err)
        return quotes, errors

    @staticmethod
    def _quote_row(q: dict) -> dict:
        price = float(q.get("live_price") or 0)
        volume = float(q.get("volume") or 0)
        prev = float(q.get("prev_close") or 0)
        high = float(q.get("day_high") or 0)
        low = float(q.get("day_low") or 0)
        return {
            "price": price,
            "prev_close": prev,
            "volume": volume,
            "traded_value": price * volume,
            "change_pct": float(q.get("day_change_percentage") or 0),
            "range_pct": ((high - low) / prev * 100) if prev and high and low else 0.0,
            "upper_circuit": float(q.get("upper_circuit") or 0) or None,
            "lower_circuit": float(q.get("lower_circuit") or 0) or None,
        }

    def quote_frame(self, master: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
        quotes, errors = self.quote_codes(master["code"])
        rows = [self._quote_row(quotes[c]) if c in quotes else None for c in master["code"]]
        have = [r is not None for r in rows]
        frame = master[have].reset_index(drop=True)
        frame = pd.concat([frame, pd.DataFrame([r for r in rows if r is not None])], axis=1)
        return frame, errors

    # -------------------------------------------------------------- universe
    def market_quotes(self, exchange: str) -> tuple[pd.DataFrame, dict[str, str]]:
        """Quotes for every tradable stock on the exchange (cached 5 minutes)."""
        key = ("quotes", exchange.upper())
        cached = _CACHE.get(key, UNIVERSE_TTL)
        if cached is not None:
            return cached
        frame, errors = self.quote_frame(self.equity_master(exchange))
        if not frame.empty:
            frame = frame[frame["price"] > 0].reset_index(drop=True)
        _CACHE.set(key, (frame, errors))
        return frame, errors

    def universe(
        self,
        exchange: str = "NSE",
        limit: int = 25,
        timeframe: str = "swing",
        include_bse_only: bool = True,
        bse_only_min_traded_value: float = BSE_ONLY_MIN_TRADED_VALUE,
        bse_only_min_range_pct: float = BSE_ONLY_MIN_RANGE_PCT,
    ) -> dict:
        """Pick the scan list and return the full quote frame for sector breadth.

        * NSE / BSE: top ``limit`` names on that exchange by traded value.
        * NSE+BSE: NSE leaders plus BSE-only names (ISIN not listed on NSE) that
          pass a traded-value and intraday-range (volatility) filter. Dual-listed
          companies are scanned once, on NSE, so they are not double counted.
        """
        exchange = exchange.upper()
        errors: dict[str, str] = {}

        def tradable(frame: pd.DataFrame) -> pd.DataFrame:
            return frame[~frame["t2t"]] if timeframe == "intraday" else frame

        if exchange in ("NSE", "BSE"):
            quotes, errors = self.market_quotes(exchange)
            quotes = tradable(quotes.assign(listing=exchange))
            picked = quotes.sort_values(["traded_value", "change_pct"], ascending=False).head(limit)
            return {"selected": picked.reset_index(drop=True), "market": quotes, "errors": errors, "bse_only": pd.DataFrame()}

        nse, nse_err = self.market_quotes("NSE")
        bse, bse_err = self.market_quotes("BSE")
        errors = {**nse_err, **bse_err}
        nse = tradable(nse.assign(listing="NSE"))
        # Any NSE listing (all series) means the company is not BSE-only.
        master = self.instruments()
        nse_isins = set(master.loc[master["EXCH"] == "NSE", "ISIN"]) - {""} if "ISIN" in master else set()
        bse_only = tradable(bse[~bse["isin"].isin(nse_isins)].assign(listing="BSE only"))
        eligible = bse_only[
            (bse_only["traded_value"] >= bse_only_min_traded_value)
            & (bse_only["range_pct"] >= bse_only_min_range_pct)
            & (bse_only["price"] >= BSE_ONLY_MIN_PRICE)
        ].sort_values("traded_value", ascending=False)

        if include_bse_only and not eligible.empty:
            bse_slots = min(len(eligible), max(1, limit // 5))
        else:
            bse_slots = 0
        picked = pd.concat(
            [
                nse.sort_values(["traded_value", "change_pct"], ascending=False).head(limit - bse_slots),
                eligible.head(bse_slots),
            ]
        )
        market = pd.concat([nse, bse_only])
        return {"selected": picked.reset_index(drop=True), "market": market, "errors": errors, "bse_only": eligible}

    # --------------------------------------------------------------- candles
    def _candles(self, code: str, interval: str, days: int) -> pd.DataFrame:
        end = datetime.now(timezone.utc)
        return self._candles_range(code, interval, end - timedelta(days=days), end)

    def _candles_range(self, code: str, interval: str, start: datetime, end: datetime) -> pd.DataFrame:
        payload = json_or_raise(
            self._get(
                f"/market/historical/{interval}",
                {
                    "scrip-codes": code,
                    "start_time": int(start.timestamp() * 1000),
                    "end_time": int(end.timestamp() * 1000),
                },
            )
        )
        data = payload.get("data") or {}
        candles = (data.get(code) or {}).get("candles") if isinstance(data, dict) else None
        if not candles:
            raise NoData(f"No candles returned for {code}")
        df = pd.DataFrame(candles).rename(
            columns={"ts": "timestamp", "o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"}
        )
        if "timestamp" not in df or "close" not in df:
            raise MalformedResponse(f"Candle payload for {code} lacks ts/close")
        if "volume" not in df:
            df["volume"] = 0.0
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)
        for col in ("open", "high", "low", "close", "volume"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.set_index("timestamp")[["open", "high", "low", "close", "volume"]].dropna(subset=["close"])
        df = df[~df.index.duplicated(keep="last")].sort_index()
        return df

    # Measured 2026-12-16: one request returns at most ~1 year of daily or
    # ~1 week of 15-minute candles, so long ranges are fetched in chunks.
    CHUNK_DAYS = {"1day": 360, "15minute": 7}

    def history_between(self, code: str, interval: str, start: datetime, end: datetime) -> pd.DataFrame:
        """Candles for an arbitrary date range (used by the backtester)."""
        if "_" not in code:
            code = self.resolve_symbol(code)
        step = timedelta(days=self.CHUNK_DAYS.get(interval, 7))
        frames, cursor = [], start
        while cursor < end:
            chunk_end = min(cursor + step, end)
            try:
                frames.append(self._candles_range(code, interval, cursor, chunk_end))
            except NoData:
                pass
            cursor = chunk_end
        if not frames:
            raise NoData(f"No candles for {code} between {start:%Y-%m-%d} and {end:%Y-%m-%d}")
        df = pd.concat(frames)
        return df[~df.index.duplicated(keep="last")].sort_index()

    def history(self, code: str, timeframe: str = "swing") -> pd.DataFrame:
        if "_" not in code:
            code = self.resolve_symbol(code)
        interval, days = TIMEFRAMES[timeframe]
        key = ("candles", code, timeframe)
        cached = _CACHE.get(key, CANDLE_TTL[timeframe])
        if cached is not None:
            return cached
        df = self._candles(code, interval, days)
        _CACHE.set(key, df)
        return df

    # --------------------------------------------------------------- indices
    def _index_code(self, name: str) -> str | None:
        master = self.index_instruments()
        wanted = INDEX_ALIASES.get(name.upper(), name).upper()
        match = master[master["INDEX_NAME"].str.upper() == wanted]
        if match.empty:
            return None
        row = match.iloc[0]
        prefix = "NIDX" if row["EXCH"] == "NSE" else "BIDX"
        return f"{prefix}_{row['SECURITY_ID']}"

    def index_snapshot(self, names: Iterable[str] = ("NIFTY 50", "NIFTY BANK", "INDIA VIX", "SENSEX")) -> pd.DataFrame:
        codes = {n: self._index_code(n) for n in names}
        codes = {n: c for n, c in codes.items() if c}
        if not codes:
            return pd.DataFrame()
        quotes, _ = self.quote_codes(codes.values())
        rows = []
        for name, code in codes.items():
            q = quotes.get(code)
            if q:
                rows.append(
                    {
                        "name": name,
                        "ticker": code,
                        "price": float(q.get("live_price") or 0),
                        "change_pct": float(q.get("day_change_percentage") or 0),
                        "source": "INDstocks",
                    }
                )
        return pd.DataFrame(rows)

    def index_history(self, name: str, timeframe: str = "swing") -> pd.DataFrame:
        code = self._index_code(name)
        if not code:
            raise NoData(f"Index not in master: {name}")
        return self.history(code, timeframe)


def clear_caches() -> None:
    _CACHE.clear()
    STATS.reset()
