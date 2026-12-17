"""Command-line backtest on INDstocks history.

    python -m app.backtest.run --mode swing --stocks 50 --years 3 --capital 1000000
    python -m app.backtest.run --mode intraday --stocks 30 --months 6

Writes trades.csv, summary.json and equity.csv to --out (default backtest_output/).
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from app.backtest.engine import (
    BacktestConfig, BacktestResult, IntradayContexts, apply_capital_limit, backtest_symbol, daily_contexts, summarize,
)
from app.config import load_dotenv
from app.core.models import Timeframe
from app.technical.indicators import IST


def last_closed_session_end(now: datetime) -> datetime:
    """End of the newest finished session (15:30 IST). Running during market
    hours would otherwise pull in today's half-built session: trades opened
    today get no square-off and show up as "open at end of data"."""
    t = pd.Timestamp(now).tz_convert(IST)
    close = t.normalize() + timedelta(hours=15, minutes=30)
    if t < close:
        close -= timedelta(days=1)
    return close.tz_convert("UTC").to_pydatetime()


def load(provider, codes: list[str], interval: str, start: datetime, end: datetime) -> dict[str, pd.DataFrame]:
    def one(code):
        try:
            df = provider.history_between(code, interval, start, end)
            # Keep only bars from finished sessions (the API may return the live one).
            cutoff = pd.Timestamp(last_closed_session_end(end)).tz_convert(IST).date()
            return code, df[df.index.tz_convert(IST).date <= cutoff]
        except Exception as exc:  # reported, not fatal
            print(f"  skip {code}: {type(exc).__name__}: {exc}")
            return code, None

    with ThreadPoolExecutor(max_workers=4) as pool:
        return {c: df for c, df in pool.map(one, codes) if df is not None and len(df) > 0}


def run(mode: str, stocks: int, start: datetime, end: datetime, capital: float, risk_pct: float, max_pos_pct: float, out: Path) -> dict:
    from app.data.indstocks_provider import INDStocksProvider

    load_dotenv()
    p = INDStocksProvider()
    tf = Timeframe.SWING if mode == "swing" else Timeframe.INTRADAY
    cfg = BacktestConfig(timeframe=tf, capital=capital, risk_pct=risk_pct, max_position_pct=max_pos_pct)
    t0 = time.monotonic()

    uni = p.universe("NSE", limit=stocks, timeframe="intraday" if tf == Timeframe.INTRADAY else "swing")["selected"]
    codes = dict(zip(uni["code"], uni["symbol"]))
    sectors = dict(zip(uni["symbol"], uni["sector"]))
    nifty, vix = p._index_code("NIFTY 50"), p._index_code("INDIA VIX")

    # Daily NIFTY needs ~60 extra sessions so the 20-day trend exists on day one.
    warm_start = start - timedelta(days=120 if tf == Timeframe.INTRADAY else 30)
    daily_idx = load(p, [nifty, vix], "1day", warm_start - timedelta(days=90), end)
    nifty_daily, vix_daily = daily_idx.get(nifty), daily_idx.get(vix)

    if tf == Timeframe.SWING:
        candles = load(p, list(codes), "1day", warm_start - timedelta(days=200), end)
        ctx = daily_contexts(nifty_daily, vix_daily)
        context_at = lambda ts: ctx.get(ts, ctx[max(ctx)])  # noqa: E731
        benchmark = nifty_daily
    else:
        candles = load(p, list(codes), "15minute", warm_start - timedelta(days=10), end)
        intr = load(p, [nifty, vix], "15minute", warm_start - timedelta(days=10), end)
        ictx = IntradayContexts(intr[nifty], intr.get(vix), nifty_daily)
        context_at = ictx.at
        benchmark = intr[nifty]
    load_s = time.monotonic() - t0
    print(f"Loaded {len(candles)} stocks in {load_s:.0f}s")

    all_trades, seen = [], {}
    for code, df in candles.items():
        sym = codes[code]
        tr, counts = backtest_symbol(sym, df, cfg, context_at, benchmark, sectors.get(sym) or None)
        all_trades += [t for t in tr if t["signal_time"] >= pd.Timestamp(start)]
        for k, v in counts.items():
            seen[k] = seen.get(k, 0) + v
    trades = pd.DataFrame(all_trades)
    trades, skipped = apply_capital_limit(trades, capital)

    bench = nifty_daily[nifty_daily.index >= pd.Timestamp(start)]["close"]
    bench_ret = round((bench.iloc[-1] / bench.iloc[0] - 1) * 100, 2) if len(bench) > 1 else None
    result = BacktestResult(cfg, trades, skipped, seen, bench_ret, (start.date().isoformat(), end.date().isoformat()))
    summary = summarize(result)
    summary.update({
        "mode": mode, "stocks_requested": stocks, "stocks_loaded": len(candles), "period": result.period,
        "capital": capital, "risk_pct": risk_pct, "max_position_pct": max_pos_pct,
        "cost_pct_round_trip": cfg.cost_pct, "slippage_pct_per_side": cfg.slippage_pct,
        "signals_seen": seen, "runtime_s": round(time.monotonic() - t0, 1),
    })

    out.mkdir(parents=True, exist_ok=True)
    if not trades.empty:
        trades.to_csv(out / f"{mode}_trades.csv", index=False)
        eq = trades.sort_values("exit_time")[["exit_time", "net_pnl"]].copy()
        eq["equity"] = capital + eq["net_pnl"].cumsum()
        eq.to_csv(out / f"{mode}_equity.csv", index=False)
    (out / f"{mode}_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["swing", "intraday"], default="swing")
    ap.add_argument("--stocks", type=int, default=50)
    ap.add_argument("--years", type=float, default=None, help="swing lookback (default 3)")
    ap.add_argument("--months", type=float, default=None, help="intraday lookback (default 6)")
    ap.add_argument("--capital", type=float, default=1_000_000)
    ap.add_argument("--risk-pct", type=float, default=1.0)
    ap.add_argument("--max-position-pct", type=float, default=25.0)
    ap.add_argument("--out", type=Path, default=Path("backtest_output"))
    a = ap.parse_args()
    end = last_closed_session_end(datetime.now(timezone.utc))
    if a.mode == "swing":
        start = end - timedelta(days=365.25 * (a.years or 3))
    else:
        start = end - timedelta(days=30.4 * (a.months or 6))
    s = run(a.mode, a.stocks, start, end, a.capital, a.risk_pct, a.max_position_pct, a.out)
    print(json.dumps({k: v for k, v in s.items() if not isinstance(v, dict)}, indent=2, default=str))


if __name__ == "__main__":
    main()
