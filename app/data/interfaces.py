from __future__ import annotations

from typing import Protocol

import pandas as pd


class MarketDataProvider(Protocol):
    """What the scan pipeline needs from a data source (INDstocks, Yahoo, Demo)."""

    name: str
    supports_sectors: bool

    def universe(self, exchange: str, limit: int, timeframe: str, include_bse_only: bool, **kwargs) -> dict:
        """Return {"selected", "market", "errors", "bse_only"}; selected has symbol/exchange/code/listing/sector."""

    def history(self, code: str, timeframe: str) -> pd.DataFrame:
        """OHLCV candles indexed by UTC timestamp, oldest first."""

    def index_snapshot(self) -> pd.DataFrame:
        """Rows of name/ticker/price/change_pct/source for NIFTY 50, NIFTY BANK, INDIA VIX."""

    def index_history(self, name: str, timeframe: str) -> pd.DataFrame:
        """Candles for an index, same shape as history()."""
