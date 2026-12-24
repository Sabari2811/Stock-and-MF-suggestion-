"""Today's suggestions, and a paper journal of how past ones worked out."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from stock_engine.backtest import choose, manage, open_position
from stock_engine.panel import Panel
from stock_engine.strategies import (
    LongTermRules, SwingRules, long_term_scores, market_ok, rsi, swing_signals,
)

JOURNAL_COLUMNS = ["date", "symbol", "close", "atr"]


def load_context(path: str | Path | None) -> dict:
    """Optional IND Money notes per symbol, collected through its connector.

    {"INFY": {"analyst_buy_pct": 80, "analyst_upside_pct": 12, "news": ["negative", "positive"]}}
    """
    return json.loads(Path(path).read_text()) if path else {}


def _cautions(symbol: str, context: dict) -> list[str]:
    info = context.get(symbol)
    if info is None:
        return []
    out = []
    negative = info.get("news", [])[:5].count("negative")
    if negative >= 3:
        out.append(f"{negative} of the last 5 news items are negative")
    if (info.get("analyst_upside_pct") or 0) < 0:
        out.append("trades above the average analyst target")
    return out


def _view(symbol: str, context: dict) -> dict:
    info = context.get(symbol, {})
    return {
        "analyst_buy_pct": info.get("analyst_buy_pct"),
        "analyst_upside_pct": info.get("analyst_upside_pct"),
        "cautions": _cautions(symbol, context),
    }


def _facts(p: Panel, symbol: str) -> dict:
    """The figures the rules look at, as of the last close."""
    c, day = p.close[symbol], p.close.index[-1]
    return {
        "above_50d_avg_pct": round(100 * float(c[day] / c.iloc[-50:].mean() - 1), 1),
        "above_200d_avg_pct": round(100 * float(c[day] / c.iloc[-200:].mean() - 1), 1),
        "traded_crore_a_day": round(float(p.value[symbol].iloc[-60:].median()) / 1e7),
    }


def swing_ideas(p: Panel, rules: SwingRules, context: dict, capital: float, risk=0.01, limit=10) -> list[dict]:
    sig = swing_signals(p, rules)
    day = p.close.index[-1]
    today = sig.entry.loc[day]
    nifty = p.benchmark.iloc[-1] / p.benchmark.iloc[-61] - 1
    ideas = []
    for s in sig.rank.loc[day][today].sort_values(ascending=False).index[:limit]:
        close, a = float(p.close.at[day, s]), float(sig.atr.at[day, s])
        stop_distance = rules.stop_atr * a
        ideas.append({
            "rank": len(ideas) + 1, "symbol": s, "score": round(float(sig.rank.at[day, s]), 2),
            "close": round(close, 2),
            "beat_nifty_60d_pct": round(100 * float(close / p.close[s].iloc[-61] - 1 - nifty), 1),
            "daily_range_pct": round(100 * a / close, 1), "rsi": round(float(rsi(p.close[[s]]).iat[-1, 0])),
            **_facts(p, s),
            "buy_up_to": round(close + rules.max_gap_atr * a, 2),
            "stop_loss": round(close - stop_distance, 2),
            "target": round(close + rules.target_r * stop_distance, 2) if rules.target_r else None,
            "trail_by": round(rules.trail_atr * a, 2) if rules.trail_atr else None,
            "max_days": rules.max_days,
            "quantity": int(min(capital * risk / stop_distance, capital / limit / close)),
            "reasons": list(sig.checks), **_view(s, context),
        })
    return ideas


def long_term_ideas(p: Panel, rules: LongTermRules, context: dict, capital: float) -> list[dict]:
    day = p.close.index[-1]
    scores = long_term_scores(p, rules).loc[day]
    can_buy = not rules.market_filter or bool(market_ok(p, 200).loc[day])
    c = p.close
    ideas = []
    for s in choose(scores, set(), rules, can_buy):
        close = float(c.at[day, s])
        ideas.append({
            "rank": len(ideas) + 1, "symbol": s, "score": round(float(scores[s]), 2), "close": round(close, 2),
            # The two figures the score divides: a year's return without the last month, and volatility.
            "momentum_pct": round(100 * float(c[s].iloc[-22] / c[s].iloc[-253] - 1), 1),
            "volatility_pct": round(100 * float(c[s].pct_change(fill_method=None).iloc[-252:].std() * np.sqrt(252)), 1),
            **_facts(p, s),
            "return_12m_pct": round(100 * float(close / c[s].iloc[-253] - 1), 1),
            "below_52w_high_pct": round(100 * float(1 - close / c[s].iloc[-252:].max()), 1),
            "quantity": int(capital / rules.holdings / close), **_view(s, context),
        })
    return ideas


# Paper journal ------------------------------------------------------------------
def record(path: str | Path, p: Panel, rules: SwingRules, ideas: list[dict]) -> None:
    """Add today's swing ideas once; running twice on a day changes nothing."""
    path, day = Path(path), p.close.index[-1]
    atrs = swing_signals(p, rules).atr.loc[day]
    new = pd.DataFrame(
        [{"date": day, "symbol": i["symbol"], "close": p.close.at[day, i["symbol"]], "atr": atrs[i["symbol"]]} for i in ideas],
        columns=JOURNAL_COLUMNS,
    )
    old = read_journal(path)
    both = pd.concat([f for f in (old, new) if len(f)]) if len(old) or len(new) else new
    path.parent.mkdir(parents=True, exist_ok=True)
    both.drop_duplicates(["date", "symbol"]).to_csv(path, index=False)


def read_journal(path: str | Path) -> pd.DataFrame:
    if not Path(path).exists():
        return pd.DataFrame(columns=JOURNAL_COLUMNS)
    return pd.read_csv(path, parse_dates=["date"])


def track(journal: pd.DataFrame, p: Panel, rules: SwingRules) -> pd.DataFrame:
    """Replay each recorded idea with the same entry and exit rules as the backtest."""
    dates, atrs = p.close.index, swing_signals(p, rules).atr
    rows = []
    for idea in journal.itertuples():
        row = {"date": idea.date, "symbol": idea.symbol, "status": "waiting for the next session", "return_pct": np.nan}
        rows.append(row)
        s = p.renamed.get(idea.symbol, idea.symbol)
        after = np.flatnonzero(dates > idea.date)
        if s not in p.close.columns or not len(after):
            continue
        # Express the recorded prices in today's split-adjusted terms.
        scale = p.close.at[idea.date, s] / idea.close
        entry, last = p.open.at[dates[after[0]], s], p.close[s].ffill()
        if not entry <= (idea.close + rules.max_gap_atr * idea.atr) * scale:
            row["status"] = "skipped: opened too high or did not trade"
            continue
        pos = open_position(after[0], entry, 1, idea.atr * scale, rules)
        row["status"] = "open"
        price = last.iloc[-1]
        for t in after:
            bar = tuple(f[s].iat[t] for f in (p.open, p.high, p.low, p.close))
            done = manage(pos, t, bar, last.iat[t], atrs[s].iat[t], rules)
            if done:
                price, row["status"] = done
                break
        row["return_pct"] = round(100 * (price / entry - 1), 2)
    return pd.DataFrame(rows, columns=["date", "symbol", "status", "return_pct"])
