from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.data import indstocks_provider


@pytest.fixture(autouse=True)
def _clear_provider_cache(monkeypatch):
    monkeypatch.setattr(indstocks_provider._PACER, "min_gap", 0.0)
    indstocks_provider.clear_caches()
    yield
    indstocks_provider.clear_caches()


def make_candles(n=120, drift=0.0, vol=0.004, last_volume_mult=1.0, freq="15min", seed=1, start="2026-12-01 03:45", flat_volume=False):
    """Deterministic OHLCV frame. Intraday bars only inside 03:45-09:45 UTC sessions."""
    rng = np.random.default_rng(seed)
    if freq == "15min":
        days = pd.bdate_range(start=pd.Timestamp(start).normalize(), periods=n // 25 + 2, tz="UTC")
        idx = pd.DatetimeIndex([d + pd.Timedelta(hours=3, minutes=45 + 15 * i) for d in days for i in range(25)])[:n]
    else:
        idx = pd.bdate_range(start=pd.Timestamp(start).normalize(), periods=n, tz="UTC")
    rets = drift + rng.normal(0, vol, n)
    close = 100 * np.exp(np.cumsum(rets))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) * 1.002
    low = np.minimum(open_, close) * 0.998
    volume = np.full(n, 100_000.0) if flat_volume else 100_000 * rng.lognormal(0, 0.1, n)
    volume[-1] *= last_volume_mult
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx)


class FakeResponse:
    def __init__(self, status=200, json_data=None, content=b"", headers=None):
        self.status_code = status
        self._json = json_data
        self.content = content
        self.text = content.decode() if content else str(json_data)
        self.headers = headers or {}

    def json(self):
        if self._json is None:
            raise ValueError("no json")
        return self._json


class FakeSession:
    """Routes GETs to a handler and records every call."""

    def __init__(self, handler):
        self.handler = handler
        self.calls = []

    def get(self, url, headers=None, params=None, timeout=None):
        self.calls.append((url, dict(params or {})))
        return self.handler(url, params or {})
