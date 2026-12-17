import pytest

from app.core.models import GlobalContext, MarketRegime, SignalAction, Timeframe
from app.signals.engine import evaluate, risk_plan
from tests.conftest import make_candles

BULL = GlobalContext(regime=MarketRegime.BULLISH, source="test")
BEAR = GlobalContext(regime=MarketRegime.BEARISH, source="test")
RISK = GlobalContext(regime=MarketRegime.HIGH_RISK, source="test")


def uptrend(volume_mult=3.0):
    # Steady but not stretched (RSI ~74), so the overextension filter doesn't fire.
    return make_candles(n=150, drift=0.001, vol=0.002, last_volume_mult=volume_mult)


def downtrend(volume_mult=3.0):
    return make_candles(n=150, drift=-0.001, vol=0.002, last_volume_mult=volume_mult, seed=2)


def stretched_uptrend():
    return make_candles(n=150, drift=0.002, vol=0.001, last_volume_mult=3.0)


def test_stretched_move_is_not_chased_intraday():
    s = evaluate("UP", stretched_uptrend(), Timeframe.INTRADAY, BULL, sector_score=70)
    assert s.action == SignalAction.WATCH
    assert any("stretched" in r for r in s.reasons)
    dn = evaluate("DN", make_candles(n=150, drift=-0.002, vol=0.001, last_volume_mult=3.0), Timeframe.INTRADAY, BEAR)
    assert dn.action == SignalAction.WATCH and any("stretched" in r for r in dn.reasons)


def test_big_signal_candle_is_not_chased():
    c = uptrend()
    c.iloc[-1, c.columns.get_loc("high")] = c["close"].iloc[-1] * 1.03  # one huge candle
    s = evaluate("UP", c, Timeframe.INTRADAY, BULL, sector_score=70)
    assert s.action == SignalAction.WATCH and any("x ATR" in r for r in s.reasons)


def test_strong_uptrend_with_volume_is_buy_in_bull_market():
    s = evaluate("UP", uptrend(), Timeframe.INTRADAY, BULL, sector_score=70)
    assert s.action == SignalAction.BUY
    assert s.risk.stop_loss < s.price < s.risk.target_1 < s.risk.target_2


def test_high_risk_regime_returns_no_trade():
    s = evaluate("UP", uptrend(), Timeframe.INTRADAY, RISK)
    assert s.action == SignalAction.NO_TRADE
    assert s.risk.stop_loss is None


def test_low_volume_downgrades_to_watch():
    s = evaluate("UP", uptrend(volume_mult=0.3), Timeframe.INTRADAY, BULL)
    assert s.action == SignalAction.WATCH
    assert any("relative volume" in r for r in s.reasons)


def test_bearish_market_blocks_intraday_buy_without_relative_strength():
    s = evaluate("UP", uptrend(), Timeframe.INTRADAY, BEAR)
    assert s.action == SignalAction.WATCH


def test_bearish_market_caps_swing_leader_at_accumulate():
    leader = make_candles(n=150, drift=0.006, vol=0.001, last_volume_mult=3, freq="1D")
    flat = make_candles(n=150, drift=0.0, vol=0.001, freq="1D", seed=9)
    s = evaluate("LEAD", leader, Timeframe.SWING, BEAR, benchmark=flat)
    assert s.components["relative_strength"] >= 70
    assert s.action == SignalAction.ACCUMULATE


def test_downtrend_with_volume_is_sell_and_levels_are_directional():
    s = evaluate("DN", downtrend(), Timeframe.INTRADAY, BEAR)
    assert s.action == SignalAction.SELL
    assert s.risk.target_2 < s.risk.target_1 < s.price < s.risk.stop_loss


def test_bull_market_blocks_shorts():
    s = evaluate("DN", downtrend(), Timeframe.INTRADAY, BULL)
    assert s.action == SignalAction.WATCH


def test_short_history_returns_none():
    assert evaluate("X", make_candles(n=40), Timeframe.INTRADAY, BULL) is None


def test_missing_inputs_are_reported_not_faked():
    s = evaluate("UP", uptrend(), Timeframe.INTRADAY, GlobalContext())
    assert set(s.unavailable) == {"relative_strength", "sector", "market", "news"}
    assert s.components["sector"] is None


@pytest.mark.parametrize("side", [SignalAction.BUY, SignalAction.ACCUMULATE, SignalAction.SELL])
@pytest.mark.parametrize("tf", [Timeframe.INTRADAY, Timeframe.SWING])
def test_risk_plan_positive_reward_and_direction(side, tf):
    r = risk_plan(100.0, 2.0, side, tf, ema50=90.0)
    assert r.risk_reward and r.risk_reward > 1
    assert r.entry_low <= r.entry_high
    if side == SignalAction.SELL:
        assert r.target_1 < r.entry_low and r.stop_loss > r.entry_high
    else:
        assert r.target_1 > r.entry_high and r.stop_loss < r.entry_low


def test_risk_plan_zero_atr_falls_back_to_one_percent():
    r = risk_plan(200.0, 0.0, SignalAction.BUY, Timeframe.INTRADAY)
    assert r.stop_loss < 200 and r.stop_loss > 190


def test_stock_locked_at_upper_circuit_is_no_trade():
    df = uptrend()
    price = float(df.close.iloc[-1])
    s = evaluate("LOCK", df, Timeframe.INTRADAY, BULL, upper_circuit=price)
    assert s.action == SignalAction.NO_TRADE
    assert any("upper circuit" in r for r in s.reasons)
