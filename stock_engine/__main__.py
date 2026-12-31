"""Command line: python -m stock_engine update | backtest | suggest | track"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from stock_engine import analyst, backtest, deals, fundamentals, intraday, suggest
from stock_engine.nse_mcp import NseClient
from stock_engine.panel import build
from stock_engine.rules import BAR, MOMENTUM, SWING, UNDERVALUED
from stock_engine.store import Store, update
from stock_engine.strategies import SHAPES, liquid

OUTPUT = Path("output")
IND_KEYS = Path("data/ind_keys.json")
DEALS_SHOWN = 25
SHAPES_LISTED = 60
LISTED = 10  # per swing category, as many as the backtest ever holds at once


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m stock_engine")
    parser.add_argument("--db", default="data/nse.sqlite")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("update", help="download new end-of-day data from NSE")
    bt = sub.add_parser("backtest", help="replay the rules on past data")
    bt.add_argument("--start", default="2023-01-01")
    bt.add_argument("--end")
    sg = sub.add_parser("suggest", help="print today's ideas and add them to the paper journal")
    sg.add_argument("--capital", type=float, default=100_000, help="rupees, used to size each idea")
    sub.add_parser("track", help="show how past swing ideas worked out")
    args = parser.parse_args()

    store = Store(args.db)
    OUTPUT.mkdir(exist_ok=True)
    if args.command == "update":
        today = datetime.now(ZoneInfo("Asia/Kolkata")).date()
        # NSE keeps five years, counted from today.
        symbols = update(store, NseClient(), today - timedelta(days=5 * 365), today)
        fundamentals.update(store, symbols, today.isoformat())
        deals.update(store)
        return

    panel = build(store, whole_market=args.command == "suggest")
    for warning in panel.warnings:
        print("Check:", warning)
    if args.command == "backtest":
        print_backtest(panel, args.start, args.end)
    elif args.command == "suggest":
        make_suggestions(store, panel, args.capital)
    else:
        result = suggest.track(suggest.read_journal(OUTPUT / "journal.csv"), panel, SWING, SWING["breakout"])
        print(result.to_string(index=False) if len(result) else "No swing ideas recorded yet.")


def make_suggestions(store: Store, panel, capital: float) -> None:
    day = panel.close.index[-1]
    lists = {name: suggest.swing_ideas(panel, rules, capital) for name, rules in SWING.items() if name not in SHAPES}
    tradable = liquid(panel).loc[day] & panel.sound.loc[day]
    minutes = intraday.fetch(list(tradable.index[tradable]), day)
    if minutes is not None:
        hits = {s: hit for s, f in minutes.items() if (hit := intraday.breakout(f))}
        lists["breakout-15m"] = suggest.swing_ideas(panel, SWING["breakout"], capital, only=hits)
    bought = deals.big_buyers(store.deals(), panel.close.index)
    crore = {d["symbol"]: d["bought_crore"] for d in bought if tradable.get(d["symbol"], False) and not d["transfer"]}
    found = suggest.swing_ideas(panel, SWING["breakout"], capital, only={s: {"bought_crore": x} for s, x in crore.items()})
    lists["large-deals"] = sorted(found, key=lambda i: -i["bought_crore"])
    for name, ideas in lists.items():
        lists[name] = ideas = ideas[:LISTED]
        suggest.record(OUTPUT / "journal.csv", panel, name, ideas)
    # Kept out of the top picks: many are still forming, and the breakouts lost money in both tests.
    shapes = {
        "base-patterns": suggest.shape_ideas(panel, SWING["base-patterns"], capital, {}),
        "chart-patterns": suggest.shape_ideas(panel, SWING["chart-patterns"], capital, minutes or {}),
    }
    for name, ideas in shapes.items():
        suggest.record(OUTPUT / "journal.csv", panel, name, [i for i in ideas if i["shapes"][0]["status"] == "breakout"])
    lists["momentum"] = suggest.momentum_ideas(panel, MOMENTUM, capital)
    lists["undervalued"] = suggest.undervalued_ideas(panel, UNDERVALUED, capital)

    top_lists = dict(lists)
    lists |= {name: ideas[:SHAPES_LISTED] for name, ideas in shapes.items()}

    typical, accounts, actions = analyst.typical_pe(panel), store.accounts(), store.actions()
    bar = suggest.bar(panel, BAR, capital)
    symbols = {i["symbol"] for ideas in [*lists.values(), bar["picks"]] for i in ideas}
    reviews = {s: analyst.review(panel, s, typical, accounts, actions) for s in sorted(symbols)}
    bar["picks"] = suggest.first_choice(bar["picks"], reviews)
    out = {"date": str(day.date()), "considered": int(tradable.sum()), "bar": bar, "categories": lists, "reviews": reviews,
           "deals": bought[:DEALS_SHOWN], "minutes": {"covered": len(minutes or {}), "of": int(tradable.sum())}, "top": suggest.top_picks(top_lists, reviews)}
    # The dashboard needs IND Money's id for each stock; `data/ind_keys.json` maps symbol to id.
    keys = json.loads(IND_KEYS.read_text()) if IND_KEYS.exists() else {}
    out["keys"] = {s: keys[s] for s in reviews if s in keys}
    path = OUTPUT / f"suggestions-{out['date']}.json"
    path.write_text(json.dumps(out, indent=1, allow_nan=False))  # the dashboard's database refuses NaN
    print(f"\n{out['considered']} liquid stocks considered as of {out['date']}")
    print("\nSUGGESTIONS BAR:", ", ".join(i["symbol"] for i in bar["picks"]) or "nothing to buy, NIFTY is below its 200-day average")
    print("\nTOP PICKS (checks passed)")
    for i in out["top"]:
        print(f"     {i['symbol']:<12} {i['score']}%  {', '.join(i['categories'])}")
    for name, ideas in lists.items():
        print(f"\n{name.upper()}")
        for rank, i in enumerate(ideas, 1):
            r = reviews[i["symbol"]]
            print(f"{rank:>3}. {i['symbol']:<12} {i['close']:>10}  score {i['score']:<6} checks {r['passed']}/{r['of']}  P/E {r['pe']}")
        if not ideas:
            print("  No stock passes every rule today.")
    if missing := sorted(set(reviews) - set(keys)):
        print("\nNo IND Money id yet for:", ", ".join(missing))
    print(f"\nSaved {path}")


def print_backtest(panel, start, end) -> None:
    results = {name: backtest.swing(panel, rules, start, end) for name, rules in SWING.items()}
    results["momentum"] = backtest.long_term(panel, MOMENTUM, start, end)
    results["suggestions bar"] = backtest.long_term(panel, BAR, start, end)
    results["undervalued"] = backtest.undervalued(panel, UNDERVALUED, start, end)
    for name, result in results.items():
        result.trades.to_csv(OUTPUT / f"backtest-{name}.csv", index=False)
    print(pd.DataFrame({n: r.summary(panel.benchmark) for n, r in results.items()}).T.to_string())
    print(f"\nAll liquid stocks, equally weighted: {backtest.cagr(backtest.equal_weight(panel, start, end)):.2f}% a year")


if __name__ == "__main__":
    main()
