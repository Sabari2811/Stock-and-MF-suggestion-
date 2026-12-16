from urllib.parse import unquote

import pytest

from app.data import indstocks_provider as ip
from app.data.errors import AuthError, MalformedResponse
from tests.conftest import FakeResponse, FakeSession

HEADER = "EXCH,SEGMENT,SECURITY_ID,INSTRUMENT_NAME,TRADING_SYMBOL,SEM_EXCH_INSTRUMENT_TYPE,SERIES,SYMBOL_NAME,ISIN,SECTOR"
MASTER = "\n".join([
    HEADER,
    "NSE,E,2885,EQUITY,RELIANCE,ES,EQ,Reliance Industries Ltd,INE002A01018,Energy",
    "NSE,E,6005,EQUITY,RAYMOND,ES,BE,Raymond Ltd,INE301A01014,Consumer Cyclical",
    "NSE,E,9001,EQUITY,NIFTYBEES,ETF,EQ,Nippon Nifty BeES,INF204K01ZH0,ETF",
    "NSE,E,9002,EQUITY,071NSETEST,Other,EQ,071NSETEST,INE000000000,Miscellaneous",
    "BSE,E,500325,EQUITY,RELIANCE,ES,A,Reliance Industries Ltd,INE002A01018,Energy",
    "BSE,E,500330,EQUITY,RAYMOND,ES,T,Raymond Ltd,INE301A01014,Consumer Cyclical",
    "BSE,E,539984,EQUITY,HIIL,Other,B,Hindusthan Insulators,INE799B01025,Technology",
    "BSE,E,526433,EQUITY,ASMTEC,ES,T,ASM Technologies,INE867C01010,Technology",
    "BSE,E,543920,EQUITY,TINY,ES,B,Tiny Co,INE0TINY0001,Technology",
    "BSE,E,700001,EQUITY,SDL2044,DBT,F,SDL 2044,IN1020240348,Miscellaneous",
]).encode()
INDEX_MASTER = b"EXCH,SEGMENT,SECURITY_ID\nNSE,NIFTY 50,40000001\nNSE,BANK NIFTY,40000003\nNSE,India VIX,40000107\nBSE,SENSEX,40000006\n"

QUOTES = {
    "NSE_2885": {"live_price": 1240, "volume": 10_000_000, "day_change_percentage": -2.4, "prev_close": 1271, "day_high": 1273, "day_low": 1238},
    "NSE_6005": {"live_price": 1080, "volume": 50_000, "day_change_percentage": 1.0, "prev_close": 1069, "day_high": 1090, "day_low": 1060},
    "BSE_500325": {"live_price": 1240, "volume": 200_000, "day_change_percentage": -2.4, "prev_close": 1271, "day_high": 1273, "day_low": 1238},
    "BSE_500330": {"live_price": 1084, "volume": 70_000, "day_change_percentage": -5.0, "prev_close": 1141, "day_high": 1141, "day_low": 1080},
    "BSE_539984": {"live_price": 1415, "volume": 300_000, "day_change_percentage": 2.0, "prev_close": 1387, "day_high": 1430, "day_low": 1375},
    "BSE_526433": {"live_price": 6720, "volume": 9_000, "day_change_percentage": -0.7, "prev_close": 6768, "day_high": 6900, "day_low": 6566},
    "BSE_543920": {"live_price": 15, "volume": 1000, "day_change_percentage": 9.0, "prev_close": 14, "day_high": 15.5, "day_low": 13.8},
    "NIDX_40000001": {"live_price": 25666.7, "day_change_percentage": -0.9},
    "NIDX_40000003": {"live_price": 63250.9, "day_change_percentage": -1.3},
    "NIDX_40000107": {"live_price": 14.58, "day_change_percentage": 2.3},
    "BIDX_40000006": {"live_price": 83537.3, "day_change_percentage": -1.1},
}


def api(url, params):
    if url.endswith("/market/instruments"):
        return FakeResponse(content=MASTER if params["source"] == "equity" else INDEX_MASTER)
    if url.endswith("/market/quotes/full"):
        codes = unquote(params["scrip-codes"]).split(",")
        data = {c: QUOTES[c] for c in codes if c in QUOTES}
        errors = {c: {"error_code": "QUOTE_NOT_AVAILABLE"} for c in codes if c not in QUOTES}
        return FakeResponse(json_data={"status": "success", "data": data, "errors": errors})
    raise AssertionError(url)


@pytest.fixture
def provider():
    return ip.INDStocksProvider(token="test-token", session=FakeSession(api))


def test_equity_master_filters_etfs_debt_and_test_symbols(provider):
    nse = provider.equity_master("NSE")
    assert set(nse.symbol) == {"RELIANCE", "RAYMOND"}
    bse = provider.equity_master("BSE")
    assert set(bse.symbol) == {"RELIANCE", "RAYMOND", "HIIL", "ASMTEC", "TINY"}
    assert bse.set_index("symbol").loc["RAYMOND", "t2t"]


def test_bse_universe_is_not_empty(provider):
    """Regression: BSE has no SERIES=EQ, so the old filter returned nothing."""
    u = provider.universe("BSE", limit=10)
    assert len(u["selected"]) == 5


def test_nse_plus_bse_adds_only_liquid_volatile_bse_only_names(provider):
    u = provider.universe("NSE+BSE", limit=10, timeframe="swing")
    picked = u["selected"]
    assert list(picked[picked.listing == "BSE only"].symbol) == ["HIIL", "ASMTEC"]
    # Dual-listed companies (RELIANCE, RAYMOND) are never added as BSE-only
    assert not set(u["bse_only"].symbol) & {"RELIANCE", "RAYMOND"}
    # TINY fails both traded-value and price filters
    assert "TINY" not in set(u["bse_only"].symbol)


def test_intraday_skips_trade_to_trade_groups(provider):
    u = provider.universe("NSE+BSE", limit=10, timeframe="intraday")
    syms = set(u["selected"].symbol)
    assert "ASMTEC" not in syms and "RAYMOND" not in syms and "HIIL" in syms


def test_quote_batches_respect_batch_size(provider, monkeypatch):
    monkeypatch.setattr(ip, "QUOTE_BATCH_SIZE", 2)
    quotes, errors = provider.quote_codes(["NSE_2885", "NSE_6005", "BSE_500325", "BSE_999"])
    calls = [p for u, p in provider.session.calls if u.endswith("quotes/full")]
    assert len(calls) == 2 and all(len(p["scrip-codes"].split(",")) <= 2 for p in calls)
    assert len(quotes) == 3 and errors == {"BSE_999": "QUOTE_NOT_AVAILABLE"}


def test_index_snapshot_uses_nidx_prefix_and_master_names(provider):
    snap = provider.index_snapshot().set_index("name")
    assert snap.loc["NIFTY 50", "ticker"] == "NIDX_40000001"
    assert snap.loc["NIFTY BANK", "ticker"] == "NIDX_40000003"
    assert snap.loc["INDIA VIX", "price"] == pytest.approx(14.58)
    assert snap.loc["SENSEX", "ticker"] == "BIDX_40000006"


def test_resolve_symbol_handles_suffixes(provider):
    assert provider.resolve_symbol("RELIANCE.NS") == "NSE_2885"
    assert provider.resolve_symbol("RELIANCE.BO") == "BSE_500325"
    assert provider.resolve_symbol("HIIL.BSE") == "BSE_539984"
    with pytest.raises(KeyError):
        provider.resolve_symbol("NOPE")


def test_auth_error_is_not_retried():
    session = FakeSession(lambda u, p: FakeResponse(status=401, content=b"unauthorized"))
    p = ip.INDStocksProvider(token="bad", session=session)
    with pytest.raises(AuthError):
        p.instruments()
    assert len(session.calls) == 1


def test_rate_limit_is_retried_then_succeeds(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    state = {"n": 0}

    def flaky(url, params):
        state["n"] += 1
        if state["n"] < 3:
            return FakeResponse(status=429, json_data={"error": "Rate limit exceeded"}, headers={"Retry-After": "0"})
        return api(url, params)

    p = ip.INDStocksProvider(token="t", session=FakeSession(flaky))
    assert len(p.instruments()) == 10
    assert state["n"] == 3


def test_malformed_quote_payload_raises(provider):
    provider.session.handler = lambda u, p: FakeResponse(content=b"<html>oops</html>")
    with pytest.raises(MalformedResponse):
        provider.quote_codes(["NSE_2885"])


def test_history_parses_candles_sorted_and_deduplicated():
    candles = [{"ts": 1797413400, "o": 2, "h": 3, "l": 1, "c": 2.5, "v": 10}, {"ts": 1797412500, "o": 1, "h": 2, "l": 1, "c": 1.5, "v": 5},
               {"ts": 1797413400, "o": 2, "h": 3, "l": 1, "c": 2.6, "v": 11}]

    def handler(url, params):
        if "historical" in url:
            assert url.endswith("/15minute")
            return FakeResponse(json_data={"data": {"NSE_2885": {"candles": candles}}})
        return api(url, params)

    p = ip.INDStocksProvider(token="t", session=FakeSession(handler))
    df = p.history("NSE_2885", "intraday")
    assert list(df.close) == [1.5, 2.6]
    assert str(df.index.tz) == "UTC" and df.index.is_monotonic_increasing
