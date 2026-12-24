"""Day-by-day portfolio replay. Decisions use the close; orders fill at the next open."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from stock_engine.panel import Panel
from stock_engine.strategies import (
    LongTermRules, SwingRules, liquid, long_term_scores, market_ok, swing_signals, value_scores,
)

# Per side, as a fraction of traded value: STT 0.1%, exchange/SEBI/stamp/GST/DP about 0.02%,
# plus 0.1% slippage. Brokerage beyond that and capital-gains tax are not included.
COST = 0.0022


@dataclass
class Result:
    equity: pd.Series
    trades: pd.DataFrame

    def summary(self, benchmark: pd.Series) -> dict:
        e, b = self.equity, benchmark.reindex(self.equity.index)
        out = {
            "cagr_pct": cagr(e), "max_drawdown_pct": _drawdown(e),
            "nifty_cagr_pct": cagr(b), "nifty_max_drawdown_pct": _drawdown(b),
            "trades": len(self.trades),
        }
        if len(self.trades):
            r = self.trades["return_pct"]
            pnl = self.trades["pnl"]
            out |= {
                "win_rate_pct": 100 * (r > 0).mean(), "avg_trade_pct": r.mean(),
                "profit_factor": pnl[pnl > 0].sum() / max(-pnl[pnl < 0].sum(), 1e-9),
                "avg_days_held": self.trades["days"].mean(),
            }
        return {k: round(float(v), 2) if k != "trades" else v for k, v in out.items()}


def cagr(e: pd.Series) -> float:
    years = (e.index[-1] - e.index[0]).days / 365.25
    return 100 * ((e.iloc[-1] / e.iloc[0]) ** (1 / years) - 1)


def _drawdown(e: pd.Series) -> float:
    return 100 * (e / e.cummax() - 1).min()


def _trade(symbol, pos, day_no, dates, price, reason) -> dict:
    proceeds = pos["qty"] * price * (1 - COST)
    return {
        "symbol": symbol, "entry_date": dates[pos["day"]], "exit_date": dates[day_no],
        "entry": pos["entry"], "exit": price, "qty": pos["qty"], "reason": reason,
        "days": day_no - pos["day"], "pnl": proceeds - pos["cost"],
        "return_pct": 100 * (proceeds / pos["cost"] - 1),
    }


def open_position(day: int, price: float, qty: float, atr: float, rules: SwingRules) -> dict:
    risk = rules.stop_atr * atr
    return {
        "day": day, "entry": price, "qty": qty, "cost": qty * price * (1 + COST),
        "stop": price - risk, "top": price, "missing": 0, "time_up": False,
        "target": price + rules.target_r * risk if rules.target_r else None,
    }


def manage(pos: dict, day: int, bar, last_close: float, atr: float, rules: SwingRules):
    """Apply one day to an open swing position. Returns (exit price, reason) or None.

    When a stop and a target fall in the same bar, the stop is assumed to come first.
    """
    o, h, l, c = bar
    if np.isnan(o):  # no trading that day
        pos["missing"] += 1
        return (last_close, "stopped trading") if pos["missing"] >= 10 else None
    pos["missing"] = 0
    if pos["time_up"]:
        return o, "time limit"
    if l <= pos["stop"]:
        return min(o, pos["stop"]), "stop"
    if pos["target"] and h >= pos["target"]:
        return max(o, pos["target"]), "target"
    pos["top"] = max(pos["top"], c)
    if rules.trail_atr:
        pos["stop"] = max(pos["stop"], pos["top"] - rules.trail_atr * atr)
    pos["time_up"] = day - pos["day"] >= rules.max_days
    return None


def swing(p: Panel, rules: SwingRules, start=None, end=None, capital=1_000_000,
          risk=0.01, max_positions=10) -> Result:
    sig = swing_signals(p, rules)
    dates = p.close.index
    days = np.flatnonzero((dates >= pd.Timestamp(start or dates[0])) & (dates <= pd.Timestamp(end or dates[-1])))
    O, H, L, C = (x.to_numpy() for x in (p.open, p.high, p.low, p.close))
    last_close = p.close.ffill().to_numpy()
    entry, rank, A = sig.entry.to_numpy(), sig.rank.to_numpy(), sig.atr.to_numpy()
    cash, book, trades, equity = float(capital), {}, [], []

    for t in days:
        # Entries come first, so a slot freed during the day is only reused tomorrow.
        # Yesterday's signals, best first, at today's open.
        if t > days[0]:
            worth = cash + sum(b["qty"] * last_close[t - 1, j] for j, b in book.items())
            picks = [j for j in np.flatnonzero(entry[t - 1]) if j not in book]
            for j in sorted(picks, key=lambda j: -rank[t - 1, j]):
                if len(book) >= max_positions:
                    break
                price, a = O[t, j], A[t - 1, j]
                if np.isnan(price) or price > C[t - 1, j] + rules.max_gap_atr * a:
                    continue
                risk_per_share = rules.stop_atr * a
                budget = min(worth / max_positions, cash) / (1 + COST)
                qty = int(min(worth * risk / risk_per_share, budget / price))
                if qty < 1:
                    continue
                pos = open_position(t, price, qty, a, rules)
                cash -= pos["cost"]
                book[j] = pos

        for j in list(book):
            pos = book[j]
            done = manage(pos, t, (O[t, j], H[t, j], L[t, j], C[t, j]), last_close[t, j], A[t, j], rules)
            if done is None:
                continue
            price, reason = done
            cash += pos["qty"] * price * (1 - COST)
            trades.append(_trade(p.close.columns[j], pos, t, dates, price, reason))
            del book[j]
        equity.append(cash + sum(b["qty"] * last_close[t, j] for j, b in book.items()))
    return Result(pd.Series(equity, index=dates[days]), pd.DataFrame(trades))


def month_ends(dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last session of each completed month."""
    s = pd.Series(dates, index=dates)
    ends = s.groupby([dates.year, dates.month]).last()
    return pd.DatetimeIndex(ends.iloc[:-1])


def choose(scores: pd.Series, held: set, rules: LongTermRules, can_buy: bool) -> list:
    ranked = list(scores.dropna().sort_values(ascending=False).index)
    keep = [s for s in ranked[: rules.keep_within] if s in held][: rules.holdings]
    if can_buy:
        keep += [s for s in ranked if s not in keep][: rules.holdings - len(keep)]
    return keep


def equal_weight(p: Panel, start=None, end=None) -> pd.Series:
    """Every liquid stock in the universe, rebalanced daily, before costs: what picking has to beat."""
    returns = p.close.pct_change(fill_method=None).where(liquid(p).shift(1, fill_value=False))
    return (1 + returns.mean(axis=1).fillna(0)).loc[start:end].cumprod()


def long_term(p: Panel, rules: LongTermRules, start=None, end=None) -> Result:
    return monthly(p, long_term_scores(p, rules), rules, start, end)


def undervalued(p: Panel, rules: LongTermRules, start=None, end=None) -> Result:
    return monthly(p, value_scores(p), rules, start, end)


def monthly(p: Panel, scores: pd.DataFrame, rules: LongTermRules, start=None, end=None, capital=1_000_000) -> Result:
    """Review monthly. Each new name gets 1/holdings of the portfolio; unfilled slots stay in cash."""
    dates = p.close.index
    in_range = dates[(dates >= pd.Timestamp(start or dates[0])) & (dates <= pd.Timestamp(end or dates[-1]))]
    can_buy = market_ok(p, 200) if rules.market_filter else pd.Series(True, index=dates)
    last_close = p.close.ffill()
    decide = set(month_ends(dates))
    cash, book, trades, equity, plan = float(capital), {}, [], [], None

    for day in in_range:
        t = dates.get_loc(day)
        if plan is not None:
            opens = p.open.loc[day]
            worth = cash + sum(b["qty"] * last_close.at[dates[t - 1], s] for s, b in book.items())
            slot = worth / rules.holdings
            for s in [s for s in book if s not in plan]:
                pos = book.pop(s)
                price = opens[s] if pd.notna(opens[s]) else last_close.at[day, s]
                cash += pos["qty"] * price * (1 - COST)
                trades.append(_trade(s, pos, t, dates, price, "dropped out of the ranking"))
            for s in plan:  # winners run; only new names are bought
                if s in book or pd.isna(opens[s]):
                    continue
                qty = int(min(slot, cash) / (1 + COST) / opens[s])
                if qty > 0:
                    cost = qty * opens[s] * (1 + COST)
                    cash -= cost
                    book[s] = {"day": t, "entry": opens[s], "qty": qty, "cost": cost}
            plan = None
        if day in decide:
            plan = choose(scores.loc[day], set(book), rules, bool(can_buy[day]))
        equity.append(cash + sum(b["qty"] * last_close.at[day, s] for s, b in book.items()))
    return Result(pd.Series(equity, index=in_range), pd.DataFrame(trades))
