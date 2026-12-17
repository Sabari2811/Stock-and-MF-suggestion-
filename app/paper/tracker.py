"""Paper trading: log the scanner's actionable signals and replay them on live candles.

Fills and exits are replayed on 1-minute candles when the provider has them, so
the order of prices inside a 15-minute bar is known (a bar that touched both
the stop and Target 1 is no longer guessed as a stop). Falls back to 15-minute
bars with the conservative stop-first rule.

Nothing here places orders. Each new BUY/SELL (Intraday) or BUY/ACCUMULATE
(Swing) signal is stored once per day per symbol and side, sized with the
dashboard's capital and risk settings. On every refresh the stored plans are
replayed with ``trade_plan.simulate`` on the 15-minute candles that came after
the signal was seen, so the book shows fills, Target 1 partials, breakeven and
trailing stops, the 15:20 square-off, and rupee P&L after costs.
"""
from __future__ import annotations

import json
import os
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from app.core.models import RiskPlan, SignalAction, Timeframe
from app.signals import trade_plan

IST = "Asia/Kolkata"
TRADEABLE = {
    Timeframe.INTRADAY: {SignalAction.BUY, SignalAction.SELL},
    Timeframe.SWING: {SignalAction.BUY, SignalAction.ACCUMULATE},
}
# Round-trip charges + slippage (both sides) as % of entry value; same as the backtest.
COST_PCT = {Timeframe.INTRADAY: 0.06 + 0.10, Timeframe.SWING: 0.25 + 0.10}
# Swing plans allow 3 sessions to fill; on today's 15-minute bars give the whole day.
SWING_FILL_BARS_INTRADAY_DATA = 1000
BAR = {"15m": pd.Timedelta(minutes=15), "1m": pd.Timedelta(minutes=1)}
# Fill windows expressed in bars of each size (Intraday: 4 x 15m = 60 x 1m).
FILL_BARS = {
    "15m": {Timeframe.INTRADAY: trade_plan.FILL_WINDOW_BARS[Timeframe.INTRADAY], Timeframe.SWING: SWING_FILL_BARS_INTRADAY_DATA},
    "1m": {Timeframe.INTRADAY: trade_plan.FILL_WINDOW_BARS[Timeframe.INTRADAY] * 15, Timeframe.SWING: SWING_FILL_BARS_INTRADAY_DATA},
}
SESSION_UTC = ("03:45", "10:00")
_window_lock = threading.Lock()


@contextmanager
def _fill_window(bars: str):
    with _window_lock:
        saved = dict(trade_plan.FILL_WINDOW_BARS)
        trade_plan.FILL_WINDOW_BARS.update(FILL_BARS[bars])
        try:
            yield
        finally:
            trade_plan.FILL_WINDOW_BARS.clear()
            trade_plan.FILL_WINDOW_BARS.update(saved)


def paper_modes() -> set[Timeframe]:
    """Timeframes to paper-trade (env PAPER_MODES, e.g. "swing" or "swing,intraday"). Default: Swing only."""
    raw = os.getenv("PAPER_MODES", "swing")
    return {Timeframe(m.strip().upper()) for m in raw.split(",") if m.strip()}


def paper_dir() -> Path:
    return Path(os.getenv("PAPER_DIR", "paper_trades"))


def today_ist(now: datetime | None = None) -> str:
    return pd.Timestamp(now or datetime.now(timezone.utc)).tz_convert(IST).date().isoformat()


class PaperBook:
    def __init__(self, day: str | None = None, directory: Path | None = None):
        self.day = day or today_ist()
        self.dir = Path(directory or paper_dir())
        self.path = self.dir / f"signals_{self.day}.json"
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {"signals": [], "scans": []}

    @property
    def signals(self) -> list[dict]:
        return self.data["signals"]

    def save(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1))
        tmp.replace(self.path)

    def record(self, result, now: datetime | None = None) -> int:
        """Add new tradeable, sized signals from a ScanResult. Returns how many were added."""
        generated = getattr(result, "diagnostics", {}).get("generated_at")
        now = now or (pd.Timestamp(generated).to_pydatetime() if generated else datetime.now(timezone.utc))
        if today_ist(now) != self.day:
            return 0
        tf = Timeframe(result.timeframe)
        if tf not in paper_modes():
            return 0
        if any(x["at"] == now.isoformat() and x["timeframe"] == tf.value for x in self.data["scans"]):
            return 0  # same (cached) scan seen again on a dashboard rerun
        seen = {(s["timeframe"], s["symbol"], s["action"]) for s in self.signals}
        added = 0
        counts: dict[str, int] = {}
        for s in result.signals:
            counts[s.action.value] = counts.get(s.action.value, 0) + 1
            if s.action not in TRADEABLE[tf] or not s.risk.quantity:
                continue
            key = (tf.value, s.symbol, s.action.value)
            if key in seen:
                continue
            seen.add(key)
            added += 1
            self.signals.append({
                "timeframe": tf.value, "symbol": s.symbol, "exchange": s.exchange, "action": s.action.value,
                "score": round(s.score, 1), "regime": result.context.regime.value,
                "scanned_at": now.isoformat(),
                "last_candle": s.last_candle.isoformat() if s.last_candle else None,
                "price": s.price, "risk": s.risk.model_dump(mode="json"),
            })
        self.data["scans"].append({"at": now.isoformat(), "timeframe": tf.value, "counts": counts,
                                   "regime": result.context.regime.value, "added": added})
        self.save()
        return added

    def evaluate(self, provider) -> pd.DataFrame:
        """Replay every stored signal on the 15-minute candles seen after it."""
        rows = [replay(s, provider, self.day) for s in self.signals]
        return pd.DataFrame(rows)


def _code(provider, signal: dict) -> str:
    symbol = signal["symbol"]
    if hasattr(provider, "resolve_symbol"):
        symbol = provider.resolve_symbol(symbol, signal.get("exchange", "NSE"))
    return symbol


def _candles(provider, signal: dict, day: str) -> tuple[pd.DataFrame, str]:
    """1-minute candles for the day when available, else the 15-minute history."""
    code = _code(provider, signal)
    if hasattr(provider, "history_between"):
        start = pd.Timestamp(f"{day} {SESSION_UTC[0]}", tz="UTC")
        end = min(pd.Timestamp(f"{day} {SESSION_UTC[1]}", tz="UTC"), pd.Timestamp.now(tz="UTC"))
        try:
            m1 = provider.history_between(code, "1minute", start.to_pydatetime(), end.to_pydatetime())
            if m1 is not None and not m1.empty:
                return m1, "1m"
        except Exception:
            pass  # fall back to 15-minute bars
    return provider.history(code, "intraday"), "15m"


def replay(signal: dict, provider, day: str) -> dict:
    tf = Timeframe(signal["timeframe"])
    plan = RiskPlan(**signal["risk"])
    r = signal["risk"]
    base = {
        "time_ist": pd.Timestamp(signal["scanned_at"]).tz_convert(IST).strftime("%H:%M"),
        "mode": tf.value, "symbol": signal["symbol"], "action": signal["action"], "score": signal["score"],
        "regime": signal["regime"], "qty": r.get("quantity"), "entry_low": r.get("entry_low"),
        "entry_high": r.get("entry_high"), "stop": r.get("stop_loss"), "t1": r.get("target_1"), "t2": r.get("target_2"),
        "entry_fill": None, "last": signal.get("price"), "status": "waiting", "exit_reason": None,
        "exit_time": None, "t1_hit": None, "r": None, "gross_pnl": None, "costs": None, "net_pnl": None, "bars": None,
    }
    try:
        candles, bars = _candles(provider, signal, day)
    except Exception as exc:  # one bad symbol must not break the book
        return {**base, "status": f"data error: {type(exc).__name__}"}
    # Include the 15-minute bar that was still forming when the signal was seen,
    # so a fill or stop in the first minutes after the scan is not missed.
    base["bars"] = bars
    after = candles[candles.index + BAR[bars] > pd.Timestamp(signal["scanned_at"])]
    after = after[after.index.tz_convert(IST).date == pd.Timestamp(day).date()]
    if after.empty:
        return base
    base["last"] = float(after["close"].iloc[-1])
    if tf == Timeframe.SWING:
        plan = plan.model_copy(update={"max_hold_bars": None, "max_hold_after_t1_bars": None})
    with _fill_window(bars):
        res = trade_plan.simulate(plan, SignalAction(signal["action"]), tf, after)
    if res["status"] in ("not_filled", "no_trade"):
        missed = "entry not reached yet" if tf == Timeframe.SWING else "not filled (entry zone missed)"
        return {**base, "status": missed, "gross_pnl": 0.0, "costs": 0.0, "net_pnl": 0.0}
    qty = plan.quantity or 0
    gross = qty * res["pnl_per_share"]
    costs = qty * res["entry_price"] * COST_PCT[tf] / 100
    status = "closed" if res["status"] == "closed" else "open"
    exit_time = res.get("exit_time") if status == "closed" else None
    return {
        **base, "status": status, "exit_reason": res.get("exit_reason") if status == "closed" else None,
        "entry_fill": round(res["entry_price"], 2), "t1_hit": bool(res.get("t1_hit")),
        "exit_time": pd.Timestamp(exit_time).tz_convert(IST).strftime("%H:%M") if exit_time is not None else None,
        "r": res.get("r"), "gross_pnl": round(gross, 2), "costs": round(costs, 2), "net_pnl": round(gross - costs, 2),
    }


def summarize(book: pd.DataFrame) -> dict:
    if book.empty:
        return {"net": 0.0, "realised": 0.0, "unrealised": 0.0, "closed": 0, "open": 0, "wins": 0, "losses": 0,
                "costs": 0.0, "signals": 0, "by_mode": {}}
    pnl = book["net_pnl"].fillna(0.0)
    closed = book["status"] == "closed"
    open_ = book["status"] == "open"
    return {
        "net": float(pnl.sum()),
        "realised": float(pnl[closed].sum()),
        "unrealised": float(pnl[open_].sum()),
        "closed": int(closed.sum()),
        "open": int(open_.sum()),
        "wins": int((closed & (pnl > 0)).sum()),
        "losses": int((closed & (pnl <= 0)).sum()),
        "costs": float(book["costs"].fillna(0.0).sum()),
        "signals": int(len(book)),
        "by_mode": {m: float(g["net_pnl"].fillna(0.0).sum()) for m, g in book.groupby("mode")},
    }
