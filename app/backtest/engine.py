"""Walk-forward backtest of the live strategy on historical candles.

At every closed bar the *same* engine used by the dashboard decides
BUY / SELL / ACCUMULATE / WATCH / NO_TRADE using only data up to that bar.
Actionable signals are replayed with ``trade_plan.simulate`` from the next bar
(partial booking, breakeven, trailing stop, time limits, square-off), then
sized and charged costs. Trades are accepted in time order only while the
capital they need is free.

Known limits (also printed in the report):
* Universe is today's most-traded stocks, so it has survivorship bias.
* Sector breadth, circuit limits and news are not available historically, so
  those inputs are "unavailable" (the engine drops their weight).
* Fills assume the entry zone trades; slippage and costs are flat percentages.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd

from app.core.models import GlobalContext, SignalAction, Sizing, Timeframe
from app.market.context import build_context
from app.signals.engine import NEEDED_COLUMNS, evaluate
from app.signals.trade_plan import simulate
from app.technical.indicators import IST, enrich

TRADEABLE = {
    Timeframe.SWING: {SignalAction.BUY, SignalAction.ACCUMULATE},  # cash market: no overnight shorts
    Timeframe.INTRADAY: {SignalAction.BUY, SignalAction.SELL},
}


@dataclass
class BacktestConfig:
    timeframe: Timeframe
    capital: float = 1_000_000
    risk_pct: float = 1.0
    max_position_pct: float = 25.0
    # Round-trip statutory + brokerage costs as % of entry value.
    # Swing (delivery): STT 0.1% each side + exchange/SEBI/stamp/GST/DP ~0.05%.
    # Intraday: STT 0.025% sell side + exchange/stamp/GST/brokerage ~0.035%.
    cost_pct: float | None = None
    slippage_pct: float = 0.05  # per side
    warmup_bars: int = 120
    last_entry_ist: str = "14:45"  # intraday: no new trades after this bar

    def __post_init__(self):
        if self.cost_pct is None:
            self.cost_pct = 0.25 if self.timeframe == Timeframe.SWING else 0.06

    @property
    def sizing(self) -> Sizing:
        return Sizing(capital=self.capital, risk_pct=self.risk_pct, max_position_pct=self.max_position_pct)


@dataclass
class BacktestResult:
    config: BacktestConfig
    trades: pd.DataFrame
    skipped_for_capital: int
    signals_seen: dict = field(default_factory=dict)
    benchmark_return_pct: float | None = None
    period: tuple | None = None


def rs_series(stock: pd.DataFrame, benchmark: pd.DataFrame | None, timeframe: Timeframe, bars: int = 20) -> pd.Series:
    """Vectorised version of engine.relative_strength_score for every bar."""
    if benchmark is None or benchmark.empty:
        return pd.Series(dtype=float)
    j = pd.concat([stock["close"].rename("s"), benchmark["close"].rename("b")], axis=1, join="inner").dropna()
    diff = (j["s"] / j["s"].shift(bars) - 1) - (j["b"] / j["b"].shift(bars) - 1)
    scale = 500 if timeframe == Timeframe.INTRADAY else 250
    return (50 + diff * scale).clip(0, 100).round(1).dropna()


def daily_contexts(nifty_daily: pd.DataFrame, vix_daily: pd.DataFrame | None) -> dict:
    """Regime for each trading day from that day's close (used by swing)."""
    out = {}
    closes = nifty_daily["close"]
    for i in range(1, len(closes)):
        d = closes.index[i]
        chg = (closes.iloc[i] / closes.iloc[i - 1] - 1) * 100
        rows = [{"name": "NIFTY 50", "price": float(closes.iloc[i]), "change_pct": chg, "source": "history"}]
        if vix_daily is not None and d in vix_daily.index:
            rows.append({"name": "INDIA VIX", "price": float(vix_daily.loc[d, "close"]), "change_pct": 0.0, "source": "history"})
        out[d] = build_context(pd.DataFrame(rows), nifty_daily.iloc[: i + 1])
    return out


class IntradayContexts:
    """Regime at each 15-minute bar: NIFTY change vs previous close, live VIX,
    and NIFTY's daily trend up to the previous session."""

    def __init__(self, nifty_15m: pd.DataFrame, vix_15m: pd.DataFrame | None, nifty_daily: pd.DataFrame):
        self.n15 = nifty_15m["close"]
        self.v15 = vix_15m["close"] if vix_15m is not None and not vix_15m.empty else None
        days = nifty_daily.index.tz_convert(IST).date
        self.daily = nifty_daily
        self.day_pos = {d: i for i, d in enumerate(days)}
        self.prev_close = {d: float(nifty_daily["close"].iloc[i - 1]) for d, i in self.day_pos.items() if i > 0}
        self._cache: dict = {}

    def at(self, ts: pd.Timestamp) -> GlobalContext:
        day = ts.tz_convert(IST).date()
        if ts not in self.n15.index or day not in self.prev_close:
            return GlobalContext()
        chg = (float(self.n15.loc[ts]) / self.prev_close[day] - 1) * 100
        vix = float(self.v15.loc[ts]) if self.v15 is not None and ts in self.v15.index else None
        key = (day, round(chg, 2), None if vix is None else round(vix, 1))
        if key not in self._cache:
            rows = [{"name": "NIFTY 50", "price": float(self.n15.loc[ts]), "change_pct": chg, "source": "history"}]
            if vix is not None:
                rows.append({"name": "INDIA VIX", "price": vix, "change_pct": 0.0, "source": "history"})
            prior = self.daily.iloc[: self.day_pos[day]]  # sessions before today only
            self._cache[key] = build_context(pd.DataFrame(rows), prior)
        return self._cache[key]


def backtest_symbol(
    symbol: str,
    candles: pd.DataFrame,
    cfg: BacktestConfig,
    context_at,
    benchmark: pd.DataFrame | None,
    sector: str | None = None,
) -> tuple[list[dict], dict]:
    tf = cfg.timeframe
    tf_key = "intraday" if tf == Timeframe.INTRADAY else "swing"
    x_all = enrich(candles, tf_key)
    valid = x_all.dropna(subset=NEEDED_COLUMNS)
    pos_of = {ts: i for i, ts in enumerate(candles.index)}
    rs = rs_series(candles, benchmark, tf)
    trades: list[dict] = []
    counts: dict[str, int] = {}
    next_free = 0
    last_h, last_m = map(int, cfg.last_entry_ist.split(":"))

    for k in range(len(valid)):
        ts = valid.index[k]
        i = pos_of[ts]
        if i < cfg.warmup_bars or i < next_free or i + 1 >= len(candles):
            continue
        if tf == Timeframe.INTRADAY:
            t = ts.tz_convert(IST)
            if (t.hour, t.minute) > (last_h, last_m):
                continue
        ctx = context_at(ts)
        sig = evaluate(
            symbol, candles, tf, ctx, enriched=valid.iloc[: k + 1],
            relative_strength=float(rs[ts]) if ts in rs.index else None,
            sector=sector, sizing=cfg.sizing,
        )
        if sig is None:
            continue
        counts[sig.action.value] = counts.get(sig.action.value, 0) + 1
        if sig.action not in TRADEABLE[tf] or not sig.risk.quantity:
            continue
        if tf == Timeframe.INTRADAY:
            day = ts.tz_convert(IST).date()
            future = candles.iloc[i + 1 :]
            future = future[future.index.tz_convert(IST).date == day]
        else:
            future = candles.iloc[i + 1 : i + 1 + 60]
        if future.empty:
            continue
        res = simulate(sig.risk, sig.action, tf, future)
        if res["status"] == "not_filled":
            continue
        qty = sig.risk.quantity
        entry = res["entry_price"]
        gross = qty * res["pnl_per_share"]
        costs = qty * entry * (cfg.cost_pct + 2 * cfg.slippage_pct) / 100
        trades.append(
            {
                "symbol": symbol,
                "signal": sig.action.value,
                "signal_time": ts,
                "entry_time": res["entry_time"],
                "exit_time": res["exit_time"],
                "entry": round(entry, 2),
                "stop_loss": sig.risk.stop_loss,
                "target_1": sig.risk.target_1,
                "target_2": sig.risk.target_2,
                "qty": qty,
                "position_value": round(qty * entry, 2),
                "t1_hit": res["t1_hit"],
                "exit_reason": res["exit_reason"],
                "bars_held": res["bars_held"],
                "r_multiple": res["r"],
                "gross_pnl": round(gross, 2),
                "costs": round(costs, 2),
                "net_pnl": round(gross - costs, 2),
                "score": sig.score,
                "regime": ctx.regime.value,
            }
        )
        next_free = pos_of.get(res["exit_time"], i) + 1
    return trades, counts


def apply_capital_limit(trades: pd.DataFrame, capital: float) -> tuple[pd.DataFrame, int]:
    """Take trades in entry order only while their position value fits in free capital."""
    if trades.empty:
        return trades, 0
    trades = trades.sort_values(["entry_time", "score"], ascending=[True, False]).reset_index(drop=True)
    open_positions: list[tuple[pd.Timestamp, float]] = []
    keep, skipped = [], 0
    for row in trades.itertuples():
        open_positions = [(t, v) for t, v in open_positions if t > row.entry_time]
        used = sum(v for _, v in open_positions)
        if used + row.position_value <= capital:
            keep.append(row.Index)
            open_positions.append((row.exit_time, row.position_value))
        else:
            skipped += 1
    return trades.loc[keep].reset_index(drop=True), skipped


def summarize(result: BacktestResult) -> dict:
    t = result.trades
    cfg = result.config
    if t.empty:
        return {"trades": 0}
    t = t.sort_values("exit_time")
    equity = cfg.capital + t["net_pnl"].cumsum()
    peak = equity.cummax().clip(lower=cfg.capital)
    dd = (equity - peak) / peak * 100
    wins, losses = t[t.net_pnl > 0], t[t.net_pnl <= 0]
    gross_win, gross_loss = wins.net_pnl.sum(), -losses.net_pnl.sum()
    days = max(1, (t.exit_time.max() - t.entry_time.min()).days)
    total = float(t.net_pnl.sum())
    years = days / 365.25
    cagr = ((1 + total / cfg.capital) ** (1 / years) - 1) * 100 if years >= 0.5 and total > -cfg.capital else None
    return {
        "trades": int(len(t)),
        "net_pnl": round(total, 0),
        "return_pct": round(total / cfg.capital * 100, 2),
        "cagr_pct": round(cagr, 2) if cagr is not None else None,
        "gross_pnl": round(float(t.gross_pnl.sum()), 0),
        "costs": round(float(t.costs.sum()), 0),
        "win_rate_pct": round(len(wins) / len(t) * 100, 1),
        "avg_win": round(float(wins.net_pnl.mean()), 0) if len(wins) else 0,
        "avg_loss": round(float(losses.net_pnl.mean()), 0) if len(losses) else 0,
        "profit_factor": round(gross_win / gross_loss, 2) if gross_loss > 0 else math.inf,
        "avg_r": round(float(t.r_multiple.mean()), 3),
        "max_drawdown_pct": round(float(dd.min()), 2),
        "t1_hit_pct": round(float(t.t1_hit.mean() * 100), 1),
        "avg_bars_held": round(float(t.bars_held.mean()), 1),
        "skipped_for_capital": result.skipped_for_capital,
        "benchmark_return_pct": result.benchmark_return_pct,
        "by_signal": t.groupby("signal").net_pnl.agg(["count", "sum", "mean"]).round(0).to_dict("index"),
        "by_exit": t.groupby("exit_reason").net_pnl.agg(["count", "sum"]).round(0).to_dict("index"),
        "by_regime": t.groupby("regime").net_pnl.agg(["count", "sum"]).round(0).to_dict("index"),
    }
