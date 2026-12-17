"""The single, canonical signal engine used by the dashboard, the API and tests.

Inputs are explicit and each one can be missing. A missing input is listed in
``Signal.unavailable`` and its weight is removed from the composite, so the
score never pretends to know something it does not (no fake 50/50 defaults).
"""
from __future__ import annotations

import math
from datetime import datetime, timezone

import pandas as pd

from app.core.models import GlobalContext, MarketRegime, RiskPlan, Signal, SignalAction, Sizing, Timeframe
from app.signals.trade_plan import manage
from app.technical.indicators import enrich

MIN_BARS = 60
NEEDED_COLUMNS = ["ema9", "ema21", "ema50", "rsi14", "atr14", "vwap", "high_20", "low_20"]
_AUTO = object()

WEIGHTS = {"technical": 0.55, "relative_strength": 0.15, "sector": 0.15, "market": 0.10, "news": 0.05}

RULES = {
    # max_rsi_buy / min_rsi_sell / max_bar_atr: skip chasing a move that is already
    # stretched (very high RSI, or the signal candle itself spans >= N x ATR).
    Timeframe.INTRADAY: {"buy": 68, "sell": 32, "min_rel_volume": 1.2, "sl_atr": 1.2,
                         "max_rsi_buy": 80, "min_rsi_sell": 20, "max_bar_atr": 2.0},
    Timeframe.SWING: {"buy": 66, "sell": 34, "min_rel_volume": 1.0, "sl_atr": 1.5,
                      "max_rsi_buy": None, "min_rsi_sell": None, "max_bar_atr": None},
}


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _num(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) or math.isinf(v) else v


def market_score(context: GlobalContext) -> float | None:
    return {
        MarketRegime.BULLISH: 70.0,
        MarketRegime.NEUTRAL: 50.0,
        MarketRegime.BEARISH: 30.0,
        MarketRegime.HIGH_RISK: 40.0,
    }.get(context.regime) if context.source != "unknown" else None


def relative_strength_score(stock: pd.DataFrame, benchmark: pd.DataFrame | None, timeframe: Timeframe, bars: int = 20) -> float | None:
    """Stock return minus benchmark return over the same closed bars, mapped to 0-100."""
    if benchmark is None or benchmark.empty or stock.empty:
        return None
    joined = pd.concat([stock["close"].rename("s"), benchmark["close"].rename("b")], axis=1, join="inner").dropna()
    if len(joined) <= bars:
        return None
    s_ret = joined["s"].iloc[-1] / joined["s"].iloc[-1 - bars] - 1
    b_ret = joined["b"].iloc[-1] / joined["b"].iloc[-1 - bars] - 1
    scale = 500 if timeframe == Timeframe.INTRADAY else 250
    return round(_clamp(50 + (s_ret - b_ret) * scale, 0, 100), 1)


def technical_view(x: pd.DataFrame, timeframe: Timeframe) -> dict:
    last = x.iloc[-1]
    close = float(last.close)
    trend = 1 if close > last.ema9 > last.ema21 else (-1 if close < last.ema9 < last.ema21 else 0)
    momentum = _clamp((_num(last.ret_20) or 0) / (6 if timeframe == Timeframe.INTRADAY else 15), -1, 1)
    breakout = 1 if close > last.high_20 else (-1 if close < last.low_20 else 0)
    r = float(last.rsi14)
    if 55 <= r <= 78:
        rsi_bias = 1.0
    elif 22 <= r <= 45:
        rsi_bias = -1.0
    else:
        rsi_bias = 0.0  # neutral band, or stretched beyond 78 / below 22
    if timeframe == Timeframe.INTRADAY:
        anchor = 1 if close > last.vwap else -1
        score = 50 + 18 * trend + 10 * anchor + 8 * momentum + 8 * breakout + 6 * rsi_bias
    else:
        anchor = 1 if close > last.ema50 else -1
        score = 50 + 20 * trend + 10 * anchor + 10 * momentum + 6 * breakout + 4 * rsi_bias
    return {
        "score": _clamp(score, 0, 100),
        "trend": trend,
        "anchor": anchor,
        "momentum": momentum,
        "breakout": breakout,
        "rsi_bias": rsi_bias,
    }


def risk_plan(price: float, atr_value: float | None, side: SignalAction, timeframe: Timeframe, ema50: float | None = None) -> RiskPlan:
    """ATR-based levels. Risk/reward is computed from the entry midpoint, not assumed."""
    a = atr_value if atr_value and atr_value > 0 else price * 0.01
    sl_mult = RULES[timeframe]["sl_atr"]
    if side == SignalAction.BUY:
        lo, hi = price - 0.25 * a, price + 0.10 * a
        sl = price - sl_mult * a
    elif side == SignalAction.ACCUMULATE:
        lo, hi = price - 1.0 * a, price
        sl = price - 2.0 * a
        if ema50 and ema50 < lo:
            # Give the trend room down to the 50-EMA, but never more than 3 ATR:
            # after a big run-up the EMA can sit 30-40% below price.
            sl = max(min(sl, ema50 - 0.5 * a), price - 3.0 * a)
    elif side == SignalAction.SELL:
        lo, hi = price - 0.10 * a, price + 0.25 * a
        sl = price + sl_mult * a
    else:
        return RiskPlan()
    entry = (lo + hi) / 2
    risk = abs(entry - sl)
    if side == SignalAction.SELL:
        t1, t2 = entry - 1.5 * risk, entry - 2.5 * risk
    else:
        t1, t2 = entry + 1.5 * risk, entry + 2.5 * risk
    return RiskPlan(
        entry_low=round(lo, 2),
        entry_high=round(hi, 2),
        stop_loss=round(sl, 2),
        target_1=round(t1, 2),
        target_2=round(t2, 2),
        risk_reward=round(abs(t1 - entry) / risk, 2) if risk else None,
    )


def _stretched_reason(rsi: float | None, bar_atr: float | None, rules: dict, side: str) -> str:
    why = []
    limit = rules["max_rsi_buy"] if side == "buy" else rules["min_rsi_sell"]
    if rsi is not None and limit is not None and (rsi >= limit if side == "buy" else rsi <= limit):
        why.append(f"RSI {rsi:.0f} is {'above' if side == 'buy' else 'below'} {limit}")
    if bar_atr is not None and rules["max_bar_atr"] is not None and bar_atr >= rules["max_bar_atr"]:
        why.append(f"the last candle spans {bar_atr:.1f}x ATR")
    return f"Move already stretched ({' and '.join(why)}): don't chase, wait for a pullback."


def evaluate(
    symbol: str,
    candles: pd.DataFrame,
    timeframe: Timeframe,
    context: GlobalContext,
    *,
    exchange: str = "NSE",
    listing: str | None = None,
    sector: str | None = None,
    sector_score: float | None = None,
    benchmark: pd.DataFrame | None = None,
    news_score: float | None = None,
    upper_circuit: float | None = None,
    lower_circuit: float | None = None,
    sizing: Sizing | None = None,
    enriched: pd.DataFrame | None = None,
    relative_strength=_AUTO,
) -> Signal | None:
    """Score one stock from closed candles plus market/sector/RS/news context.

    ``enriched`` lets the backtester pass a precomputed indicator frame that
    ends at the bar being evaluated (all indicators are causal), and
    ``relative_strength`` a precomputed score, so a walk-forward run does not
    recompute every indicator on every bar. Live scans leave both unset.
    """
    if enriched is not None:
        x = enriched
    else:
        if candles is None or candles.empty or len(candles) < MIN_BARS:
            return None
        tf_key = "intraday" if timeframe == Timeframe.INTRADAY else "swing"
        x = enrich(candles, tf_key).dropna(subset=NEEDED_COLUMNS)
    if x.empty:
        return None
    last = x.iloc[-1]
    price = float(last.close)
    tech = technical_view(x, timeframe)
    rel_vol = _num(last.relative_volume)
    rs = relative_strength_score(candles, benchmark, timeframe) if relative_strength is _AUTO else relative_strength
    mkt = market_score(context)
    news = _clamp(50 + news_score, 0, 100) if news_score is not None else None

    components = {"technical": round(tech["score"], 1), "relative_strength": rs, "sector": sector_score, "market": mkt, "news": news}
    unavailable = [k for k, v in components.items() if v is None]
    total_w = sum(WEIGHTS[k] for k, v in components.items() if v is not None)
    score = sum(WEIGHTS[k] * v for k, v in components.items() if v is not None) / total_w
    score = round(_clamp(score, 0, 100), 1)
    coverage = total_w  # 0.55..1.0
    confidence = round(_clamp(abs(score - 50) * 2 * coverage, 0, 100), 1)

    rules = RULES[timeframe]
    reasons: list[str] = []
    volume_ok = rel_vol is not None and rel_vol >= rules["min_rel_volume"]

    rsi_now = _num(last.rsi14)
    atr_now = _num(last.atr14)
    bar_atr = (float(last.high) - float(last.low)) / atr_now if atr_now else None
    big_bar = rules["max_bar_atr"] is not None and bar_atr is not None and bar_atr >= rules["max_bar_atr"]
    stretched_up = (rules["max_rsi_buy"] is not None and rsi_now is not None and rsi_now >= rules["max_rsi_buy"]) or big_bar
    stretched_down = (rules["min_rsi_sell"] is not None and rsi_now is not None and rsi_now <= rules["min_rsi_sell"]) or big_bar

    at_upper = bool(upper_circuit) and price >= upper_circuit * 0.998
    at_lower = bool(lower_circuit) and price <= lower_circuit * 1.002

    if context.regime == MarketRegime.HIGH_RISK:
        action = SignalAction.NO_TRADE
        reasons.append("High-risk market (India VIX elevated or index falling sharply): no fresh trades.")
    elif at_upper or at_lower:
        action = SignalAction.NO_TRADE
        reasons.append(
            f"Price is locked at the {'upper' if at_upper else 'lower'} circuit "
            f"({upper_circuit if at_upper else lower_circuit}): orders may not fill, so no fresh trade."
        )
    elif score >= rules["buy"] and tech["trend"] == 1:
        if not volume_ok:
            action = SignalAction.WATCH
            reasons.append(f"Bullish setup but relative volume {rel_vol or 0:.2f}x is below {rules['min_rel_volume']}x: wait for participation.")
        elif context.regime == MarketRegime.BEARISH and (rs or 0) < 70:
            action = SignalAction.WATCH
            reasons.append("Bullish setup against a bearish market and without strong relative strength: wait.")
        elif context.regime == MarketRegime.BEARISH and timeframe == Timeframe.SWING:
            action = SignalAction.ACCUMULATE
            reasons.append("Strong relative-strength leader in a bearish market: accumulate in small parts, no full BUY.")
        elif stretched_up:
            action = SignalAction.WATCH
            reasons.append(_stretched_reason(rsi_now, bar_atr, rules, "buy"))
        elif timeframe == Timeframe.SWING and tech["breakout"] != 1 and score < 75:
            action = SignalAction.ACCUMULATE
            reasons.append("Uptrend intact without a fresh breakout: accumulate on dips inside the entry zone.")
        else:
            action = SignalAction.BUY
            reasons.append(f"Bullish trend with {rel_vol:.2f}x relative volume; composite score {score}.")
    elif score <= rules["sell"] and tech["trend"] == -1:
        if not volume_ok:
            action = SignalAction.WATCH
            reasons.append(f"Bearish setup but relative volume {rel_vol or 0:.2f}x is below {rules['min_rel_volume']}x: wait.")
        elif context.regime == MarketRegime.BULLISH and (rs if rs is not None else 50) > 30:
            action = SignalAction.WATCH
            reasons.append("Bearish setup against a bullish market: shorting the tide is low-probability, wait.")
        elif stretched_down:
            action = SignalAction.WATCH
            reasons.append(_stretched_reason(rsi_now, bar_atr, rules, "sell"))
        else:
            action = SignalAction.SELL
            reasons.append(f"Bearish trend with {rel_vol:.2f}x relative volume; composite score {score}.")
            if timeframe == Timeframe.SWING:
                reasons.append("Swing SELL means exit/avoid longs; cash-market shorts cannot be carried overnight.")
    elif timeframe == Timeframe.SWING and tech["trend"] == 1 and tech["anchor"] == 1 and score >= 60 and context.regime != MarketRegime.BEARISH:
        action = SignalAction.ACCUMULATE
        reasons.append("Constructive swing trend above the 50-EMA: staggered accumulation only.")
    else:
        action = SignalAction.WATCH
        reasons.append("Setup is not strong or aligned enough for a fresh trade.")

    # Explainability: list the evidence behind the score.
    trend_txt = {1: "price > EMA9 > EMA21 (uptrend)", -1: "price < EMA9 < EMA21 (downtrend)", 0: "EMAs not aligned"}
    reasons.append(f"Trend: {trend_txt[tech['trend']]}.")
    anchor_name = "VWAP" if timeframe == Timeframe.INTRADAY else "50-EMA"
    reasons.append(f"Price is {'above' if tech['anchor'] == 1 else 'below'} {anchor_name}.")
    if tech["breakout"]:
        reasons.append(f"{'Breakout above' if tech['breakout'] == 1 else 'Breakdown below'} the prior 20-bar range.")
    reasons.append(f"RSI {float(last.rsi14):.0f}.")
    if rs is not None:
        reasons.append(f"Relative strength vs NIFTY 50: {rs:.0f}/100.")
    if sector_score is not None and sector:
        reasons.append(f"Sector '{sector}' strength: {sector_score:.0f}/100.")
    if news_score is not None and abs(news_score) >= 10:
        reasons.append(f"Stock news tone {'positive' if news_score > 0 else 'negative'} (supporting evidence only).")
    if context.regime_reasons:
        reasons.append("Market: " + "; ".join(context.regime_reasons))
    if unavailable:
        reasons.append("Not used (unavailable): " + ", ".join(unavailable) + ".")

    risk = risk_plan(price, _num(last.atr14), action, timeframe, _num(last.ema50))
    risk = manage(risk, action, timeframe, _num(last.atr14), price, sizing)
    invalidation = []
    if risk.stop_loss is not None:
        invalidation.append(f"Invalid if price closes beyond the stop-loss {risk.stop_loss}.")
    if risk.max_hold_bars:
        invalidation.append(f"Exit if Target 1 is not reached within {risk.max_hold_bars} sessions.")
    if timeframe == Timeframe.INTRADAY and action in (SignalAction.BUY, SignalAction.SELL):
        invalidation.append("Intraday: square off by 15:20 IST.")

    last_ts = x.index[-1]
    return Signal(
        symbol=symbol,
        exchange=exchange,
        timeframe=timeframe,
        action=action,
        score=score,
        confidence=confidence,
        risk=risk,
        reasons=reasons,
        invalidation=invalidation,
        generated_at=datetime.now(timezone.utc),
        price=round(price, 2),
        listing=listing or exchange,
        sector=sector or None,
        last_candle=last_ts.to_pydatetime() if hasattr(last_ts, "to_pydatetime") else None,
        components=components,
        indicators={
            "rsi14": round(float(last.rsi14), 1),
            "atr14": round(float(last.atr14), 2),
            "ema9": round(float(last.ema9), 2),
            "ema21": round(float(last.ema21), 2),
            "ema50": round(float(last.ema50), 2),
            "vwap": round(float(last.vwap), 2),
            "relative_volume": round(rel_vol, 2) if rel_vol is not None else None,
            "ret_20": round(float(last.ret_20), 2) if _num(last.ret_20) is not None else None,
            "trend": float(tech["trend"]),
            "breakout": float(tech["breakout"]),
        },
        unavailable=unavailable,
    )

