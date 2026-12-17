"""Backtest the buy-only price-action strategy on daily candles.

Each session: rank sectors by the median 20-day return of their members, keep
the top 3 (positive and at least half the members up), keep stocks in those
sectors that are up over 20 and 60 sessions, and look for a trendline or cup
& handle setup on that day's close. Entry from the next session inside the
entry band; exits replayed with ``trade_plan.simulate`` (50% at Target 1, stop
to breakeven, trailing stop, time limits). One position per stock; trades are
taken in time order only while capital is free. Costs as the swing backtest.

    python -m app.backtest.price_action --months 6 --stocks 250
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from app.backtest.engine import BacktestConfig, BacktestResult, apply_capital_limit, daily_contexts, summarize
from app.backtest.run import load
from app.config import load_dotenv
from app.core.models import SignalAction, Timeframe
from app.signals.trade_plan import simulate
from app.strategies import price_action as pa

WARMUP_DAYS = 420  # cups need up to 200 sessions of history before the first signal


def backtest(candles: dict[str, pd.DataFrame], sectors: dict[str, str], start, cfg: BacktestConfig,
             regime_at=None, top_n: int = 3) -> tuple[pd.DataFrame, dict]:
    closes = pd.DataFrame({s: df["close"] for s, df in candles.items()}).sort_index()
    strength = pa.sector_strength(closes, sectors)
    tops = {day: pa.top_sectors(strength, day, top_n) for day in closes.index}
    trades, counts = [], {"setups": 0, "unsized": 0, "not_filled": 0}
    for sym, df in candles.items():
        sec = sectors.get(sym)
        if not sec:
            continue
        df = df.sort_index()
        o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        next_free = 0
        for t in range(60, len(df) - 1):
            day = df.index[t]
            if day < pd.Timestamp(start) or t < next_free:
                continue
            if sec not in tops.get(day, ()) or not pa.momentum_ok(df["close"], t):
                continue
            setup = pa.detect(df, t)
            if setup is None:
                continue
            counts["setups"] += 1
            p = pa.plan(setup, pa.avg_range(h, l, t), cfg.sizing)
            if not p.quantity:
                counts["unsized"] += 1
                continue
            res = simulate(p, SignalAction.BUY, Timeframe.SWING, df.iloc[t + 1: t + 1 + 80])
            if res["status"] in ("not_filled", "no_trade"):
                counts["not_filled"] += 1
                continue
            entry = res["entry_price"]
            gross = p.quantity * res["pnl_per_share"]
            costs = p.quantity * entry * (cfg.cost_pct + 2 * cfg.slippage_pct) / 100
            trades.append({
                "symbol": sym, "sector": sec, "signal": setup.pattern, "signal_time": day,
                "entry_time": res["entry_time"], "exit_time": res["exit_time"], "entry": round(entry, 2),
                "stop_loss": p.stop_loss, "target_1": p.target_1, "target_2": p.target_2, "qty": p.quantity,
                "position_value": round(p.quantity * entry, 2), "t1_hit": res["t1_hit"],
                "exit_reason": res["exit_reason"], "bars_held": res["bars_held"], "r_multiple": res["r"],
                "gross_pnl": round(gross, 2), "costs": round(costs, 2), "net_pnl": round(gross - costs, 2),
                "score": round((setup.trigger - setup.stop) / setup.trigger * 100, 2),
                "regime": regime_at(day) if regime_at else "n/a", "note": setup.note,
            })
            exit_pos = df.index.get_indexer([res["exit_time"]])[0]
            next_free = (exit_pos if exit_pos >= 0 else t) + 1
    return pd.DataFrame(trades), counts


def run(months: float, stocks: int, capital: float, risk_pct: float, max_pos_pct: float, out: Path, end: datetime | None = None) -> dict:
    from app.data.indstocks_provider import INDStocksProvider

    load_dotenv()
    p = INDStocksProvider()
    t0 = time.monotonic()
    end = end or datetime.now(timezone.utc)
    start = end - timedelta(days=30.4 * months)
    cfg = BacktestConfig(timeframe=Timeframe.SWING, capital=capital, risk_pct=risk_pct, max_position_pct=max_pos_pct)

    uni = p.universe("NSE", limit=stocks, timeframe="swing")["selected"]
    uni = uni[uni["sector"].fillna("").ne("") & uni["sector"].ne("ETF")]
    code_sym = dict(zip(uni["code"], uni["symbol"]))
    sectors = dict(zip(uni["symbol"], uni["sector"]))
    raw = load(p, list(code_sym), "1day", start - timedelta(days=WARMUP_DAYS), end)
    candles = {code_sym[k]: v for k, v in raw.items()}
    nifty, vix = p._index_code("NIFTY 50"), p._index_code("INDIA VIX")
    idx = load(p, [nifty, vix], "1day", start - timedelta(days=150), end)
    ctx = daily_contexts(idx[nifty], idx.get(vix))
    regime_at = lambda d: ctx[d].regime.value if d in ctx else "n/a"  # noqa: E731
    print(f"Loaded {len(candles)} stocks in {time.monotonic() - t0:.0f}s")

    trades, counts = backtest(candles, sectors, start, cfg, regime_at)
    trades, skipped = apply_capital_limit(trades, capital)
    bench = idx[nifty][idx[nifty].index >= pd.Timestamp(start)]["close"]
    bench_ret = round((bench.iloc[-1] / bench.iloc[0] - 1) * 100, 2) if len(bench) > 1 else None
    result = BacktestResult(cfg, trades, skipped, counts, bench_ret, (start.date().isoformat(), end.date().isoformat()))
    summary = summarize(result)
    summary.update({"strategy": "price action (trendline, cup & handle), top-3 sectors, buy only",
                    "stocks_requested": stocks, "stocks_loaded": len(candles), "sectors": len(set(sectors.values())),
                    "period": result.period, "capital": capital, "risk_pct": risk_pct, "max_position_pct": max_pos_pct,
                    "cost_pct_round_trip": cfg.cost_pct, "slippage_pct_per_side": cfg.slippage_pct,
                    "counts": counts, "runtime_s": round(time.monotonic() - t0, 1)})
    if not trades.empty:
        summary["by_sector"] = trades.groupby("sector").net_pnl.agg(["count", "sum"]).round(0).to_dict("index")
    out.mkdir(parents=True, exist_ok=True)
    if not trades.empty:
        trades.to_csv(out / "price_action_trades.csv", index=False)
        eq = trades.sort_values("exit_time")[["exit_time", "net_pnl"]].copy()
        eq["equity"] = capital + eq["net_pnl"].cumsum()
        eq.to_csv(out / "price_action_equity.csv", index=False)
    (out / "price_action_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--months", type=float, default=6)
    ap.add_argument("--stocks", type=int, default=250, help="most-traded NSE stocks to draw sectors from")
    ap.add_argument("--capital", type=float, default=1_000_000)
    ap.add_argument("--risk-pct", type=float, default=1.0)
    ap.add_argument("--max-position-pct", type=float, default=25.0)
    ap.add_argument("--out", type=Path, default=Path("backtest_output"))
    a = ap.parse_args()
    s = run(a.months, a.stocks, a.capital, a.risk_pct, a.max_position_pct, a.out)
    print(json.dumps({k: v for k, v in s.items() if k not in ("by_sector",)}, indent=2, default=str))


if __name__ == "__main__":
    main()
