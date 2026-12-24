"""Today's suggestions, and a paper journal of how past ones worked out."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from stock_engine.backtest import choose, manage, open_position
from stock_engine.panel import Panel
from stock_engine.price_action import names
from stock_engine.strategies import (
    LongTermRules, SwingRules, SwingSignals, atr, long_term_scores, market_ok, swing_signals, value_scores,
)

JOURNAL_COLUMNS = ["date", "category", "symbol", "close", "atr", "risk"]


def _facts(p: Panel, symbol: str) -> dict:
    """The figures the rules look at, as of the last close."""
    c, day = p.close[symbol], p.close.index[-1]
    return {
        "above_50d_avg_pct": round(100 * float(c[day] / c.iloc[-50:].mean() - 1), 1),
        "above_200d_avg_pct": round(100 * float(c[day] / c.iloc[-200:].mean() - 1), 1),
        "traded_crore_a_day": round(float(p.value[symbol].iloc[-60:].median()) / 1e7),
    }


def _plan(close: float, a: float, stop_distance: float, rules: SwingRules, capital: float, risk=0.01, slots=10) -> dict:
    exits = {}
    if rules.trail_atr:
        exits["trail_by"] = round(rules.trail_atr * a, 2)
    if rules.target_r:
        exits["target"] = round(close + rules.target_r * stop_distance, 2)
    return {
        "buy_up_to": round(close + rules.max_gap_atr * a, 2), "stop_loss": round(close - stop_distance, 2),
        **exits, "max_days": rules.max_days,
        "quantity": int(min(capital * risk / stop_distance, capital / slots / close)),
    }


def _patterns(sig: SwingSignals, day, symbol: str) -> dict:
    """The price-action patterns found, daily ones first."""
    found = []
    for timeframe, t in sig.patterns.items():
        row = {f: table.at[day, symbol] for f, table in t.items()}
        # `level` belongs to the first name; the others were completed by the same candle.
        if matched := names(row["bits"]):
            found.append({"timeframe": timeframe, "names": matched, "level": round(float(row["level"]), 2),
                          "volume_ratio": round(float(row["volume_ratio"]), 1)})
    return {"patterns": found} if found else {}


def swing_ideas(p: Panel, rules: SwingRules, capital: float, only: dict | None = None) -> list[dict]:
    """Stocks with a signal at the last close, strongest first. `only` replaces the setup's own
    signal with stocks found elsewhere (the 15-minute scan)."""
    sig = swing_signals(p, rules)
    day = p.close.index[-1]
    rank = sig.rank.loc[day]
    chosen = rank[sig.entry.loc[day]] if only is None else rank.reindex(list(only)).dropna()
    nifty = p.benchmark.iloc[-1] / p.benchmark.iloc[-61] - 1
    ideas = []
    for s in chosen.sort_values(ascending=False).index:
        close, a = float(p.close.at[day, s]), float(sig.atr.at[day, s])
        ideas.append({
            "symbol": s, "score": round(float(rank[s]), 2), "close": round(close, 2),
            "beat_nifty_60d_pct": round(100 * float(close / p.close[s].iloc[-61] - 1 - nifty), 1),
            "daily_range_pct": round(100 * a / close, 1), **_facts(p, s), **_plan(close, a, float(sig.risk.at[day, s]), rules, capital),
            **_patterns(sig, day, s),
            **(only[s] if only else {}),
        })
    return ideas


def momentum_ideas(p: Panel, rules: LongTermRules, capital: float) -> list[dict]:
    day, c = p.close.index[-1], p.close
    scores = long_term_scores(p, rules).loc[day]
    ideas = []
    for s in choose(scores, set(), rules, not rules.market_filter or bool(market_ok(p, 200).loc[day])):
        close = float(c.at[day, s])
        ideas.append({
            "symbol": s, "score": round(float(scores[s]), 2), "close": round(close, 2),
            # The two figures the score divides: a year's return without the last month, and volatility.
            "momentum_pct": round(100 * float(c[s].iloc[-22] / c[s].iloc[-253] - 1), 1),
            "volatility_pct": round(100 * float(c[s].pct_change(fill_method=None).iloc[-252:].std() * np.sqrt(252)), 1),
            **_facts(p, s), "quantity": int(capital / rules.holdings / close),
        })
    return ideas


def undervalued_ideas(p: Panel, rules: LongTermRules, capital: float) -> list[dict]:
    day = p.close.index[-1]
    scores = value_scores(p).loc[day]
    return [
        {"symbol": s, "score": round(float(scores[s])), "close": round(float(p.close.at[day, s]), 2),
         **_facts(p, s), "quantity": int(capital / rules.holdings / p.close.at[day, s])}
        for s in choose(scores, set(), rules, True)
    ]


def top_picks(lists: dict[str, list[dict]], reviews: dict[str, dict], n: int = 10) -> list[dict]:
    """The listed stocks that pass the largest share of the analyst's checks. Ties go to the stock
    in more categories, then to the one with more checks answered. This order is not backtested."""
    found: dict[str, list[str]] = {}
    for name, ideas in lists.items():
        for i in ideas:
            found.setdefault(i["symbol"], []).append(name)
    picks = [
        {"symbol": s, "categories": names, "score": round(100 * reviews[s]["passed"] / reviews[s]["of"])}
        for s, names in found.items()
        # Too few answers say too little, and unknown figures must not count in a stock's favour.
        if reviews[s]["of"] >= 4 and not reviews[s]["newly_listed"] and not reviews[s]["demerged_on"]
    ]
    return sorted(picks, key=lambda i: (-i["score"], -len(i["categories"]), -reviews[i["symbol"]]["of"], i["symbol"]))[:n]


# Paper journal ------------------------------------------------------------------
def record(path: str | Path, p: Panel, category: str, ideas: list[dict]) -> None:
    """Add today's swing ideas once; running twice on a day changes nothing."""
    path, day = Path(path), p.close.index[-1]
    atrs = atr(p).loc[day]
    new = pd.DataFrame(
        [{"date": day, "category": category, "symbol": i["symbol"], "close": p.close.at[day, i["symbol"]], "atr": atrs[i["symbol"]],
          "risk": i["close"] - i["stop_loss"]} for i in ideas],
        columns=JOURNAL_COLUMNS,
    )
    old = read_journal(path)
    both = pd.concat([f for f in (old, new) if len(f)]) if len(old) or len(new) else new
    path.parent.mkdir(parents=True, exist_ok=True)
    both.drop_duplicates(["date", "category", "symbol"]).to_csv(path, index=False)


def read_journal(path: str | Path) -> pd.DataFrame:
    if not Path(path).exists():
        return pd.DataFrame(columns=JOURNAL_COLUMNS)
    return pd.read_csv(path, parse_dates=["date"])


def track(journal: pd.DataFrame, p: Panel, rules_for: dict[str, SwingRules], default: SwingRules) -> pd.DataFrame:
    """Replay each recorded idea with the same entry and exit rules as the backtest."""
    dates, atrs = p.close.index, atr(p)
    rows = []
    for idea in journal.itertuples():
        row = {"date": idea.date, "category": idea.category, "symbol": idea.symbol, "status": "waiting for the next session", "return_pct": np.nan}
        rows.append(row)
        rules = rules_for.get(idea.category, default)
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
        risk = getattr(idea, "risk", np.nan)
        if pd.isna(risk):  # recorded before the journal kept it
            risk = rules.stop_atr * idea.atr
        pos = open_position(after[0], entry, 1, risk * scale, rules)
        row["status"] = "open"
        price = last.iloc[-1]
        for t in after:
            bar = tuple(f[s].iat[t] for f in (p.open, p.high, p.low, p.close))
            done = manage(pos, t, bar, last.iat[t], atrs[s].iat[t], rules)
            if done:
                price, row["status"] = done
                break
        row["return_pct"] = round(100 * (price / entry - 1), 2)
    return pd.DataFrame(rows, columns=["date", "category", "symbol", "status", "return_pct"])
