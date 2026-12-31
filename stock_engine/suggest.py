"""Today's suggestions, and a paper journal of how past ones worked out."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from stock_engine import chart_patterns
from stock_engine.backtest import choose, manage, open_position
from stock_engine.intraday import volume_ratio
from stock_engine.panel import Panel
from stock_engine.price_action import names, weekly_candles
from stock_engine.strategies import (
    MAX_RISK_ATR, MIN_RISK_ATR, SHAPES, LongTermRules, SwingRules, SwingSignals, atr, average_range, liquid, long_term_scores,
    market_ok, swing_signals, value_scores,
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
    # A stock listed less than 60 sessions ago has no strength to rank by yet, so it waits.
    chosen = (rank[sig.entry.loc[day]] if only is None else rank.reindex(list(only))).dropna()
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


def _shapes(kind, day: dict, week: dict, minutes: pd.DataFrame | None, a: float) -> list[tuple]:
    """One stock's patterns of a kind from SHAPES: (timeframe, pattern, volume ratio, time of a 15-minute breakout)."""
    out = []
    close = day["close"].iloc[-1]
    for timeframe, f, shape in (("daily", day, kind.DAILY), ("weekly", week, kind.WEEKLY)):
        f = pd.DataFrame(f).dropna(subset="close")
        if len(f) < 25:
            continue
        ratio = f["volume"] / f["volume"].rolling(20).mean().shift(1)
        hit = chart_patterns.latest(f, average_range(f["high"], f["low"], f["close"]), ratio, shape, kind.judge)
        if hit and timeframe == "weekly":  # the week may have closed days ago
            above = close > hit.level
            if above != (hit.status == "breakout") or close > f["close"].iloc[-1] + a:
                hit = None
        if hit:
            out.append((timeframe, hit, ratio.iloc[-1], None))
    if minutes is not None and len(minutes) >= 50:
        ratio = volume_ratio(minutes)
        found = chart_patterns.in_session(
            minutes, average_range(minutes["high"], minutes["low"], minutes["close"]), ratio, chart_patterns.MINUTES_15)
        # NSE's official close is an average of the last half hour, so it can differ from the last candle.
        if found and (close > found[0].level) == (found[0].status == "breakout"):
            out.append(("15-minute", found[0], ratio[found[1]], found[1]))
    return out


def shape_ideas(p: Panel, rules: SwingRules, capital: float, minutes: dict[str, pd.DataFrame]) -> list[dict]:
    """Stocks with a pattern of the setup's kind, broken out or still forming. `minutes` holds
    15-minute candles, which only triangles and flags use. Every pattern carries its own
    plan; the stock's own figures repeat the first one's. Breakouts come first, then by strength."""
    kind = SHAPES[rules.setup]
    sig = swing_signals(p, rules)
    day = p.close.index[-1]
    if not market_ok(p, 50).loc[day]:
        return []
    ok = (liquid(p) & p.sound).loc[day]
    columns = list(ok.index[ok])
    week = weekly_candles(p, columns)
    nifty = p.benchmark.iloc[-1] / p.benchmark.iloc[-61] - 1
    ideas = []
    for s in columns:
        close, a, rank = float(p.close.at[day, s]), float(sig.atr.at[day, s]), float(sig.rank.at[day, s])
        if np.isnan(a) or np.isnan(rank):
            continue
        found = _shapes(kind, {f: getattr(p, f)[s] for f in week}, {f: t[s] for f, t in week.items()}, minutes.get(s), a)
        shapes = []
        for timeframe, hit, ratio, at in found:
            broke = hit.status == "breakout"
            entry = close if broke else hit.level  # a forming pattern is bought only once it breaks
            risk = max(entry - hit.stop, MIN_RISK_ATR * a)
            if risk > MAX_RISK_ATR * a:
                continue
            shapes.append({
                "timeframe": timeframe, "name": hit.name, "group": kind.GROUP[hit.name], "status": hit.status,
                "level": round(hit.level, 2), "volume_ratio": None if np.isnan(ratio) else round(float(ratio), 1),
                **({"time": at.strftime("%H:%M")} if broke and at is not None else {}),
                "entry": round(entry, 2), **_plan(entry, a, risk, rules, capital),
            })
        if not shapes:
            continue
        shapes.sort(key=lambda x: x["status"] != "breakout")  # stable: daily, weekly, 15-minute
        plan = {k: shapes[0][k] for k in ("entry", "buy_up_to", "stop_loss", "target", "max_days", "quantity")}
        ideas.append({
            "symbol": s, "score": round(rank, 2), "close": round(close, 2),
            "beat_nifty_60d_pct": round(100 * float(close / p.close[s].iloc[-61] - 1 - nifty), 1),
            "daily_range_pct": round(100 * a / close, 1), **_facts(p, s), **plan, "shapes": shapes,
        })
    return sorted(ideas, key=lambda i: (i["shapes"][0]["status"] != "breakout", -i["score"]))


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


def bar(p: Panel, rules: LongTermRules, capital: float) -> dict:
    """The few stocks the suggestions bar names, chosen among the most traded stocks, as in the backtest."""
    p = replace(p, member=p.member if p.tested is None else p.tested)
    ranked = long_term_scores(p, rules).iloc[-1].dropna().sort_values(ascending=False)
    picks = momentum_ideas(p, rules, capital)
    return {"picks": picks, "keep": list(ranked.index[: rules.keep_within]), "ranked": len(ranked)}


def first_choice(picks: list[dict], reviews: dict[str, dict]) -> list[dict]:
    """The largest share of company checks passed first; ties keep the momentum order."""
    share = lambda r: r["passed"] / r["of"] if r["of"] >= 4 else 0  # noqa: E731
    return sorted(picks, key=lambda i: -share(reviews[i["symbol"]]))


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
