from __future__ import annotations

import pandas as pd

from app.data.universe import GLOBAL, NSE_LIQUID

YAHOO_TIMEFRAMES = {"intraday": ("1mo", "15m"), "swing": ("2y", "1d")}
INDEX_TICKERS = {name: ticker for ticker, name in GLOBAL.items()}


class YahooLiveProvider:
    """Public Yahoo Finance fallback for research when no INDstocks token is set.

    Limitations (shown in the dashboard): a fixed ~50-stock starter list, no
    sector data, no discovery of BSE-only names, delayed quotes.
    """

    name = "Yahoo"
    supports_sectors = False

    def universe(self, exchange: str = "NSE", limit: int = 25, timeframe: str = "swing", include_bse_only: bool = True, **_) -> dict:
        exchange = exchange.upper()
        base = [s.rsplit(".", 1)[0] for s in NSE_LIQUID][:limit]
        if exchange == "BSE":
            codes, listing = [f"{s}.BO" for s in base], "BSE"
        else:
            # NSE+BSE: these large caps are dual-listed, so scan each once on NSE.
            codes, listing = [f"{s}.NS" for s in base], "NSE"
        selected = pd.DataFrame({"symbol": base, "exchange": listing, "code": codes, "listing": listing, "name": base, "sector": ""})
        notes = {}
        if exchange == "NSE+BSE" and include_bse_only:
            notes["BSE_ONLY"] = "BSE-only discovery needs INDstocks; Yahoo fallback scans dual-listed large caps on NSE."
        return {"selected": selected, "market": pd.DataFrame(), "errors": notes, "bse_only": pd.DataFrame()}

    def history(self, code: str, timeframe: str = "swing") -> pd.DataFrame:
        import yfinance as yf

        period, interval = YAHOO_TIMEFRAMES[timeframe]
        df = yf.download(code, period=period, interval=interval, auto_adjust=False, progress=False, group_by="column")
        if df is None or df.empty:
            return pd.DataFrame()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.columns = [str(c).lower() for c in df.columns]
        required = ["open", "high", "low", "close", "volume"]
        if not set(required).issubset(df.columns):
            return pd.DataFrame()
        df = df[required].dropna(subset=["close"])
        if df.index.tz is None:
            # Daily bars come back as naive IST dates.
            df.index = df.index.tz_localize("Asia/Kolkata").tz_convert("UTC")
        else:
            df.index = df.index.tz_convert("UTC")
        return df.sort_index()

    def index_snapshot(self, names=("NIFTY 50", "NIFTY BANK", "INDIA VIX")) -> pd.DataFrame:
        rows = []
        for name in names:
            ticker = INDEX_TICKERS.get(name)
            if not ticker:
                continue
            try:
                h = self.history(ticker, "swing").tail(2)
            except Exception:
                continue
            if len(h) == 2:
                p, q = float(h.close.iloc[-1]), float(h.close.iloc[-2])
                rows.append({"name": name, "ticker": ticker, "price": p, "change_pct": (p / q - 1) * 100, "source": "Yahoo"})
        return pd.DataFrame(rows)

    def index_history(self, name: str, timeframe: str = "swing") -> pd.DataFrame:
        return self.history(INDEX_TICKERS[name], timeframe)
