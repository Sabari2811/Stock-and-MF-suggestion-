"""One scan pipeline shared by the Streamlit dashboard and the FastAPI app."""
from __future__ import annotations

import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone

import pandas as pd

from app.core.models import GlobalContext, Signal, SignalAction, Sizing, Timeframe
from app.data.errors import NoData, categorize
from app.market.context import build_context, sector_strength
from app.signals.engine import MIN_BARS, evaluate
from app.technical.indicators import drop_incomplete_last

HISTORY_WORKERS = 4
NEWS_MAX_STOCKS = 8


def provider_name_from_env() -> str:
    explicit = os.getenv("STOCK_PROVIDER", "").strip().lower()
    if explicit in {"demo", "yahoo", "indstocks"}:
        return {"demo": "Demo", "yahoo": "Yahoo", "indstocks": "INDstocks"}[explicit]
    return "INDstocks" if os.getenv("INDSTOCKS_TOKEN") else "Yahoo"


def make_provider(name: str):
    if name == "INDstocks":
        from app.data.indstocks_provider import INDStocksProvider

        return INDStocksProvider()
    if name == "Demo":
        from app.data.demo_provider import DemoProvider

        return DemoProvider()
    from app.data.live_provider import YahooLiveProvider

    return YahooLiveProvider()


@dataclass
class ScanResult:
    provider: str
    timeframe: Timeframe
    exchange: str
    context: GlobalContext
    indices: pd.DataFrame
    signals: list[Signal]
    sectors: pd.DataFrame
    bse_only: pd.DataFrame
    diagnostics: dict
    candles: dict[str, pd.DataFrame] = field(default_factory=dict)
    news: dict[str, dict] = field(default_factory=dict)

    def table(self) -> pd.DataFrame:
        rows = []
        for s in self.signals:
            rows.append(
                {
                    "symbol": s.symbol,
                    "listing": s.listing,
                    "sector": s.sector,
                    "signal": s.action.value,
                    "score": s.score,
                    "confidence": s.confidence,
                    "price": s.price,
                    "entry_low": s.risk.entry_low,
                    "entry_high": s.risk.entry_high,
                    "stop_loss": s.risk.stop_loss,
                    "target1": s.risk.target_1,
                    "target2": s.risk.target_2,
                    "risk_reward": s.risk.risk_reward,
                    "qty": s.risk.quantity,
                    "at_risk": s.risk.capital_at_risk,
                    "rsi": s.indicators.get("rsi14"),
                    "rel_volume": s.indicators.get("relative_volume"),
                    "rel_strength": s.components.get("relative_strength"),
                    "sector_score": s.components.get("sector"),
                    "last_candle_ist": pd.Timestamp(s.last_candle).tz_convert("Asia/Kolkata").strftime("%d %b %H:%M") if s.last_candle else None,
                }
            )
        return pd.DataFrame(rows)


def run_scan(
    provider,
    exchange: str = "NSE",
    timeframe: Timeframe = Timeframe.INTRADAY,
    limit: int = 25,
    include_bse_only: bool = True,
    closed_candles_only: bool = True,
    with_news: bool = False,
    now: datetime | None = None,
    sizing: Sizing | None = None,
    **universe_kwargs,
) -> ScanResult:
    t0 = time.monotonic()
    tf = "intraday" if timeframe == Timeframe.INTRADAY else "swing"
    stats = getattr(provider, "stats", None)
    stats_before = stats.snapshot() if stats else None

    # 1. Market context
    try:
        indices = provider.index_snapshot()
    except Exception as exc:
        indices = pd.DataFrame()
        index_error = f"{categorize(exc)}: {exc}"
    else:
        index_error = None
    try:
        nifty_daily = provider.index_history("NIFTY 50", "swing")
    except Exception:
        nifty_daily = None
    context = build_context(indices, nifty_daily)
    benchmark = nifty_daily if tf == "swing" else None
    if tf == "intraday":
        try:
            benchmark = provider.index_history("NIFTY 50", "intraday")
        except Exception:
            benchmark = None
    if benchmark is not None:
        benchmark, _ = drop_incomplete_last(benchmark, tf, now) if closed_candles_only else (benchmark, False)

    # 2. Universe
    t_universe = time.monotonic()
    uni = provider.universe(exchange=exchange, limit=limit, timeframe=tf, include_bse_only=include_bse_only, **universe_kwargs)
    universe_seconds = time.monotonic() - t_universe
    selected: pd.DataFrame = uni["selected"]
    sectors = sector_strength(uni.get("market")) if getattr(provider, "supports_sectors", False) else sector_strength(None)
    sector_map = dict(zip(sectors["sector"], sectors["score"])) if not sectors.empty else {}

    # 3. Candles (bounded parallelism; INDstocks also paces requests globally)
    t_hist = time.monotonic()
    rows = selected.to_dict("records")

    def load(row: dict):
        try:
            df = provider.history(row["code"], tf)
            if df is None or df.empty:
                raise NoData("no candles")
            dropped = False
            if closed_candles_only:
                df, dropped = drop_incomplete_last(df, tf, now)
            return row, df, dropped, None
        except Exception as exc:  # categorised for diagnostics
            return row, None, False, exc

    with ThreadPoolExecutor(max_workers=HISTORY_WORKERS) as pool:
        loaded = list(pool.map(load, rows))
    history_seconds = time.monotonic() - t_hist

    # 4. Signals
    signals: list[Signal] = []
    candles: dict[str, pd.DataFrame] = {}
    failures: list[dict] = []
    partial_dropped = 0
    for row, df, dropped, exc in loaded:
        label = f"{row['symbol']} ({row.get('listing', row.get('exchange'))})"
        if exc is not None:
            failures.append({"symbol": label, "category": categorize(exc), "detail": str(exc)[:160]})
            continue
        partial_dropped += int(dropped)
        sig = evaluate(
            row["symbol"], df, timeframe, context,
            exchange=row.get("exchange", exchange), listing=row.get("listing"),
            sector=row.get("sector") or None, sector_score=sector_map.get(row.get("sector")), benchmark=benchmark,
            upper_circuit=_num(row.get("upper_circuit")), lower_circuit=_num(row.get("lower_circuit")), sizing=sizing,
        )
        if sig is None:
            failures.append({"symbol": label, "category": "short_history", "detail": f"fewer than {MIN_BARS} usable candles ({len(df)})"})
            continue
        signals.append(sig)
        candles[row["symbol"]] = df

    # 5. Stock-specific news for actionable names only (supporting evidence)
    news: dict[str, dict] = {}
    if with_news:
        from app.news.context import stock_news

        actionable = [s for s in signals if s.action in (SignalAction.BUY, SignalAction.SELL, SignalAction.ACCUMULATE)][:NEWS_MAX_STOCKS]
        names = {r["symbol"]: r.get("name") for r in rows}
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda s: (s.symbol, stock_news(s.symbol, names.get(s.symbol))), actionable))
        news = dict(results)
        by_symbol = {r["symbol"]: r for r in rows}
        for i, s in enumerate(signals):
            item = news.get(s.symbol)
            if item and item["score"] is not None:
                row = by_symbol[s.symbol]
                updated = evaluate(
                    s.symbol, candles[s.symbol], timeframe, context,
                    exchange=s.exchange, listing=s.listing, sector=s.sector,
                    sector_score=sector_map.get(row.get("sector")), benchmark=benchmark, news_score=item["score"],
                    upper_circuit=_num(row.get("upper_circuit")), lower_circuit=_num(row.get("lower_circuit")), sizing=sizing,
                )
                if updated:
                    signals[i] = updated

    order = {SignalAction.BUY: 0, SignalAction.SELL: 1, SignalAction.ACCUMULATE: 2, SignalAction.WATCH: 3, SignalAction.NO_TRADE: 4}
    signals.sort(key=lambda s: (order[s.action], -abs(s.score - 50)))

    last_candles = [s.last_candle for s in signals if s.last_candle]
    newest = max(last_candles) if last_candles else None
    stats_after = stats.snapshot() if stats else None
    diagnostics = {
        "provider": provider.name,
        "requested": len(rows),
        "returned": len(signals),
        "failed": len(failures),
        "failures_by_category": dict(Counter(f["category"] for f in failures)),
        "failures": failures,
        "universe_quote_gaps": len(uni.get("errors") or {}),
        "universe_notes": {k: v for k, v in (uni.get("errors") or {}).items() if not k[:4] in ("NSE_", "BSE_")},
        "index_error": index_error,
        "dropped_incomplete_candles": partial_dropped,
        "newest_candle_utc": newest.isoformat() if newest else None,
        "data_age_minutes": round((datetime.now(timezone.utc) - newest).total_seconds() / 60, 1) if newest else None,
        "universe_seconds": round(universe_seconds, 2),
        "history_seconds": round(history_seconds, 2),
        "total_seconds": round(time.monotonic() - t0, 2),
        "api": _diff(stats_before, stats_after),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    return ScanResult(
        provider=provider.name, timeframe=timeframe, exchange=exchange, context=context, indices=indices,
        signals=signals, sectors=sectors, bse_only=uni.get("bse_only", pd.DataFrame()), diagnostics=diagnostics,
        candles=candles, news=news,
    )


def _num(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if f != f else f


def _diff(before: dict | None, after: dict | None) -> dict | None:
    if not before or not after:
        return None
    out = {k: after[k] - before[k] for k in ("calls", "retries", "failures")}
    out["avg_latency_ms"] = after["avg_latency_ms"]
    out["last_error"] = after["last_error"]
    return out
