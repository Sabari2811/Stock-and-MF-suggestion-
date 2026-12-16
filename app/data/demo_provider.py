"""Deterministic synthetic market used for tests, CI and offline UI work.

Every number here is generated. The dashboard labels this mode clearly.
"""
from __future__ import annotations

import zlib

import numpy as np
import pandas as pd

DEMO_STOCKS = [
    ("RELIANCE", "Energy", 0.0008), ("ONGC", "Energy", -0.0004), ("NTPC", "Energy", 0.0003),
    ("POWERGRID", "Energy", 0.0002), ("COALINDIA", "Energy", -0.0002),
    ("HDFCBANK", "Financial Services", 0.0006), ("ICICIBANK", "Financial Services", 0.0009),
    ("SBIN", "Financial Services", 0.0010), ("AXISBANK", "Financial Services", 0.0004),
    ("KOTAKBANK", "Financial Services", -0.0003), ("BAJFINANCE", "Financial Services", 0.0007),
    ("INFY", "Technology", -0.0008), ("TCS", "Technology", -0.0006), ("HCLTECH", "Technology", -0.0005),
    ("WIPRO", "Technology", -0.0009), ("TECHM", "Technology", -0.0004),
    ("TATASTEEL", "Basic Materials", 0.0012), ("JSWSTEEL", "Basic Materials", 0.0009),
    ("HINDALCO", "Basic Materials", 0.0011), ("ULTRACEMCO", "Basic Materials", 0.0002),
    ("SUNPHARMA", "Healthcare", 0.0001), ("CIPLA", "Healthcare", -0.0001), ("DRREDDY", "Healthcare", 0.0000),
    ("MARUTI", "Consumer Cyclical", 0.0005), ("TMPV", "Consumer Cyclical", -0.0010),
    ("ETERNAL", "Consumer Cyclical", 0.0014), ("TITAN", "Consumer Cyclical", 0.0003),
]
DEMO_BSE_ONLY = [("HIIL", "Technology", 0.0020), ("CFF", "Aerospace & Defence", 0.0016), ("ASMTEC", "Technology", -0.0012)]

BARS = {"intraday": (300, "15min"), "swing": (400, "1D")}


def _seed(*parts: str) -> int:
    return zlib.crc32("|".join(parts).encode())


def synthetic_candles(code: str, timeframe: str, drift: float = 0.0, end: pd.Timestamp | None = None) -> pd.DataFrame:
    n, freq = BARS[timeframe]
    rng = np.random.default_rng(_seed(code, timeframe))
    end = end or pd.Timestamp("2026-12-16 09:45", tz="UTC")
    if timeframe == "intraday":
        # 25 fifteen-minute bars per session, 03:45-09:45 UTC (09:15-15:15 IST)
        days = pd.bdate_range(end=end.normalize(), periods=n // 25 + 1, tz="UTC")
        idx = pd.DatetimeIndex([d + pd.Timedelta(hours=3, minutes=45 + 15 * i) for d in days for i in range(25)])[-n:]
        vol_scale = 0.004
    else:
        idx = pd.bdate_range(end=end.normalize(), periods=n, tz="UTC")
        vol_scale = 0.016
    start = 100 + rng.random() * 2900
    rets = rng.normal(drift * (0.2 if timeframe == "intraday" else 1), vol_scale, n)
    close = start * np.exp(np.cumsum(rets))
    open_ = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, vol_scale / 4, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, vol_scale / 2, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, vol_scale / 2, n)))
    base_vol = rng.integers(200_000, 5_000_000)
    volume = (base_vol * rng.lognormal(0, 0.4, n)).round()
    volume[-1] *= 1.6 if drift > 0.0006 else 1.0
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx)


class DemoProvider:
    name = "Demo"
    supports_sectors = True

    def __init__(self):
        self._drift = {s: d for s, _, d in DEMO_STOCKS + DEMO_BSE_ONLY}

    def _market(self) -> pd.DataFrame:
        rows = []
        for listing, items in (("NSE", DEMO_STOCKS), ("BSE only", DEMO_BSE_ONLY)):
            for sym, sector, drift in items:
                c = synthetic_candles(sym, "swing", drift)
                price, prev = float(c.close.iloc[-1]), float(c.close.iloc[-2])
                exch = "NSE" if listing == "NSE" else "BSE"
                rows.append(
                    {
                        "symbol": sym, "exchange": exch, "code": f"{exch}_{sym}", "listing": listing, "name": sym,
                        "sector": sector, "price": price, "prev_close": prev, "volume": float(c.volume.iloc[-1]),
                        "traded_value": price * float(c.volume.iloc[-1]), "change_pct": (price / prev - 1) * 100,
                        "range_pct": float((c.high.iloc[-1] - c.low.iloc[-1]) / prev * 100), "t2t": False,
                    }
                )
        return pd.DataFrame(rows)

    def universe(self, exchange: str = "NSE", limit: int = 25, timeframe: str = "swing", include_bse_only: bool = True, **_) -> dict:
        market = self._market()
        nse = market[market.listing == "NSE"].sort_values("traded_value", ascending=False)
        bse_only = market[market.listing == "BSE only"]
        if exchange == "NSE":
            selected = nse.head(limit)
        elif exchange == "BSE":
            selected = pd.concat([nse.assign(exchange="BSE", listing="BSE"), bse_only.assign(listing="BSE")]).head(limit)
        else:
            k = min(len(bse_only), max(1, limit // 5)) if include_bse_only else 0
            selected = pd.concat([nse.head(limit - k), bse_only.head(k)])
        return {"selected": selected.reset_index(drop=True), "market": market, "errors": {}, "bse_only": bse_only}

    def history(self, code: str, timeframe: str = "swing") -> pd.DataFrame:
        sym = code.split("_", 1)[-1]
        return synthetic_candles(sym, timeframe, self._drift.get(sym, 0.0))

    def index_snapshot(self, names=("NIFTY 50", "NIFTY BANK", "INDIA VIX", "SENSEX")) -> pd.DataFrame:
        values = {"NIFTY 50": (25666.7, 0.42), "NIFTY BANK": (63250.9, 0.61), "INDIA VIX": (13.9, -2.1), "SENSEX": (83537.3, 0.38)}
        return pd.DataFrame(
            [{"name": n, "ticker": f"DEMO_{n}", "price": values[n][0], "change_pct": values[n][1], "source": "Demo"} for n in names if n in values]
        )

    def index_history(self, name: str, timeframe: str = "swing") -> pd.DataFrame:
        return synthetic_candles(name, timeframe, 0.0003)
