from __future__ import annotations

import pandas as pd

from app.core.models import GlobalContext, MarketRegime
from app.data.universe import GLOBAL

VIX_HIGH_RISK = 22.0
VIX_CALM = 18.0
NIFTY_CRASH_PCT = -1.75
MIN_SECTOR_MEMBERS = 5


def _yahoo_snapshot() -> pd.DataFrame:
    try:
        import yfinance as yf
    except ImportError:
        return pd.DataFrame()
    rows = []
    for ticker, name in GLOBAL.items():
        try:
            h = yf.download(ticker, period="5d", interval="1d", auto_adjust=False, progress=False)
            if isinstance(h.columns, pd.MultiIndex):
                h.columns = h.columns.get_level_values(0)
            h.columns = [str(c).lower() for c in h.columns]
            h = h.dropna(subset=["close"])
            if len(h) >= 2:
                p, q = float(h.close.iloc[-1]), float(h.close.iloc[-2])
                rows.append({"name": name, "ticker": ticker, "price": p, "change_pct": (p / q - 1) * 100, "source": "Yahoo"})
        except Exception:
            continue
    return pd.DataFrame(rows)


def global_snapshot(provider=None, include_global: bool = True) -> pd.DataFrame:
    """Provider-native Indian indices first, Yahoo for global markets and gaps."""
    rows = []
    if provider is not None and hasattr(provider, "index_snapshot"):
        try:
            indian = provider.index_snapshot()
            if not indian.empty:
                rows.extend(indian.to_dict("records"))
        except Exception:
            pass
    if include_global:
        yahoo = _yahoo_snapshot()
        if not yahoo.empty:
            existing = {r["name"] for r in rows}
            rows.extend(r for r in yahoo.to_dict("records") if r["name"] not in existing)
    return pd.DataFrame(rows)


def build_context(snapshot: pd.DataFrame, nifty_daily: pd.DataFrame | None = None) -> GlobalContext:
    """Turn index quotes (and optionally NIFTY daily candles) into a regime.

    HIGH_RISK: India VIX >= 22 or NIFTY down 1.75%+ on the day -> NO_TRADE.
    BULLISH:   NIFTY up > 0.5% with VIX < 18 (or NIFTY above its 20-day EMA).
    BEARISH:   NIFTY down > 0.5% (or below its 20-day EMA and falling).
    """
    if snapshot is None or snapshot.empty or "NIFTY 50" not in set(snapshot["name"]):
        return GlobalContext(regime=MarketRegime.NEUTRAL, regime_reasons=["NIFTY 50 data unavailable"], source="unknown")

    def val(name: str, col: str) -> float | None:
        row = snapshot[snapshot["name"] == name]
        return float(row.iloc[0][col]) if len(row) else None

    nifty = val("NIFTY 50", "change_pct") or 0.0
    bank = val("NIFTY BANK", "change_pct") or 0.0
    vix = val("INDIA VIX", "price")
    vix_chg = val("INDIA VIX", "change_pct")
    reasons = [f"NIFTY 50 {nifty:+.2f}%"]
    if vix is not None:
        reasons.append(f"India VIX {vix:.1f}")

    trend = 0
    if nifty_daily is not None and len(nifty_daily) >= 25:
        ema20 = nifty_daily["close"].ewm(span=20, adjust=False).mean()
        last = float(nifty_daily["close"].iloc[-1])
        trend = 1 if last > ema20.iloc[-1] else -1
        reasons.append(f"NIFTY {'above' if trend == 1 else 'below'} its 20-day EMA")

    if (vix is not None and vix >= VIX_HIGH_RISK) or nifty <= NIFTY_CRASH_PCT:
        regime = MarketRegime.HIGH_RISK
    elif nifty > 0.5 and (vix is None or vix < VIX_CALM):
        regime = MarketRegime.BULLISH
    elif nifty < -0.5:
        regime = MarketRegime.BEARISH
    elif trend == 1 and nifty >= 0:
        regime = MarketRegime.BULLISH
    elif trend == -1 and nifty <= 0:
        regime = MarketRegime.BEARISH
    else:
        regime = MarketRegime.NEUTRAL

    source = str(snapshot[snapshot["name"] == "NIFTY 50"].iloc[0].get("source", "provider"))
    return GlobalContext(
        nifty_change_pct=nifty,
        banknifty_change_pct=bank,
        india_vix=vix,
        india_vix_change_pct=vix_chg,
        regime=regime,
        regime_reasons=reasons,
        source=source,
    )


def market_regime(snapshot: pd.DataFrame) -> str:
    """Backward-compatible string form of :func:`build_context`."""
    ctx = build_context(snapshot)
    return "UNKNOWN" if ctx.source == "unknown" else ctx.regime.value


def sector_strength(market: pd.DataFrame) -> pd.DataFrame:
    """Sector breadth from the whole quoted universe (not just the scan list).

    score = 50 + 10 x median day change % + 40 x (advancers share - 0.5), clamped
    to 0-100. Sectors with fewer than 5 quoted stocks are left out.
    """
    if market is None or market.empty or "sector" not in market:
        return pd.DataFrame(columns=["sector", "members", "median_change_pct", "advancers_pct", "score"])
    m = market[market["sector"].astype(str).str.len() > 0]
    g = m.groupby("sector")
    out = pd.DataFrame(
        {
            "members": g.size(),
            "median_change_pct": g["change_pct"].median(),
            "advancers_pct": g["change_pct"].apply(lambda s: (s > 0).mean() * 100),
        }
    ).reset_index()
    out = out[out["members"] >= MIN_SECTOR_MEMBERS]
    out["score"] = (50 + 10 * out["median_change_pct"] + 40 * (out["advancers_pct"] / 100 - 0.5)).clip(0, 100).round(1)
    out["median_change_pct"] = out["median_change_pct"].round(2)
    out["advancers_pct"] = out["advancers_pct"].round(1)
    return out.sort_values("score", ascending=False).reset_index(drop=True)
