from datetime import datetime, timezone

import pandas as pd

from app.technical.indicators import drop_incomplete_last, enrich, rsi, vwap
from tests.conftest import make_candles


def test_vwap_resets_each_ist_session():
    df = make_candles(n=50)  # two sessions of 25 bars
    v = vwap(df, session_reset=True)
    first_bar_day2 = df.index[25]
    typical = (df.high + df.low + df.close) / 3
    assert abs(v[first_bar_day2] - typical[first_bar_day2]) < 1e-9
    assert abs(vwap(df, session_reset=False)[first_bar_day2] - typical[first_bar_day2]) > 1e-6


def test_vwap_handles_zero_volume_without_nan():
    df = make_candles(n=30)
    df.loc[df.index[:3], "volume"] = 0
    assert not vwap(df).isna().any()


def test_rsi_is_100_when_no_losses():
    s = pd.Series(range(1, 40), dtype=float)
    assert rsi(s).iloc[-1] == 100


def test_breakout_levels_do_not_look_ahead():
    df = make_candles(n=80, freq="1D")
    df.iloc[-1, df.columns.get_loc("high")] = 10_000
    x = enrich(df, "swing")
    assert x["high_20"].iloc[-1] < 10_000


def test_drop_incomplete_intraday_bar():
    df = make_candles(n=30)
    last = df.index[-1]
    trimmed, dropped = drop_incomplete_last(df, "intraday", now=last + pd.Timedelta(minutes=5))
    assert dropped and len(trimmed) == 29
    kept, dropped = drop_incomplete_last(df, "intraday", now=last + pd.Timedelta(minutes=15))
    assert not dropped and len(kept) == 30


def test_drop_incomplete_daily_bar_before_close():
    df = make_candles(n=30, freq="1D")
    day = df.index[-1]
    during = (day + pd.Timedelta(hours=8)).to_pydatetime()  # 13:30 IST
    after = (day + pd.Timedelta(hours=10, minutes=5)).to_pydatetime()  # 15:35 IST
    assert drop_incomplete_last(df, "swing", now=during)[1] is True
    assert drop_incomplete_last(df, "swing", now=after)[1] is False
    assert drop_incomplete_last(df, "swing", now=datetime(2030, 1, 1, tzinfo=timezone.utc))[1] is False
