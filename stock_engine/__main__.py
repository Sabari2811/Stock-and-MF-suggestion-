"""Command line: python -m stock_engine update | backtest | suggest | track"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from stock_engine import backtest, suggest
from stock_engine.nse_mcp import NseClient
from stock_engine.panel import build
from stock_engine.rules import LONG_TERM, SWING
from stock_engine.store import Store, update

OUTPUT = Path("output")


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m stock_engine")
    parser.add_argument("--db", default="data/nse.sqlite")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("update", help="download new end-of-day data from NSE")
    bt = sub.add_parser("backtest", help="replay the rules on past data")
    bt.add_argument("--start", default="2023-01-01")
    bt.add_argument("--end")
    sg = sub.add_parser("suggest", help="print today's ideas and add them to the paper journal")
    sg.add_argument("--capital", type=float, default=100_000, help="rupees for each of the two lists")
    sg.add_argument("--context", help="JSON file with IND Money news and analyst views")
    sub.add_parser("track", help="show how past swing ideas worked out")
    args = parser.parse_args()

    store = Store(args.db)
    if args.command == "update":
        today = datetime.now(ZoneInfo("Asia/Kolkata")).date()
        # NSE keeps five years, counted from today.
        update(store, NseClient(), today - timedelta(days=5 * 365), today)
        return

    panel = build(store)
    for warning in panel.warnings:
        print("Check:", warning)
    if args.command == "backtest":
        print_backtest(panel, args.start, args.end)
    elif args.command == "suggest":
        context = suggest.load_context(args.context)
        ideas = {
            "date": str(panel.close.index[-1].date()),
            "swing": suggest.swing_ideas(panel, SWING, context, args.capital),
            "long_term": suggest.long_term_ideas(panel, LONG_TERM, context, args.capital),
        }
        suggest.record(OUTPUT / "journal.csv", panel, SWING, ideas["swing"])
        path = OUTPUT / f"suggestions-{ideas['date']}.json"
        path.write_text(json.dumps(ideas, indent=2))
        for name in ("swing", "long_term"):
            table = pd.DataFrame(ideas[name]).drop(columns="reasons", errors="ignore")
            print(f"\n{name.replace('_', '-').upper()} as of {ideas['date']}")
            print(table.to_string(index=False) if len(table) else "No stock passes every rule today.")
        print(f"\nSaved {path}")
    else:
        result = suggest.track(suggest.read_journal(OUTPUT / "journal.csv"), panel, SWING)
        print(result.to_string(index=False) if len(result) else "No swing ideas recorded yet.")


def print_backtest(panel, start, end) -> None:
    OUTPUT.mkdir(exist_ok=True)
    rows = {}
    for name, result in {
        "swing": backtest.swing(panel, SWING, start, end),
        "long-term": backtest.long_term(panel, LONG_TERM, start, end),
    }.items():
        rows[name] = result.summary(panel.benchmark)
        result.trades.to_csv(OUTPUT / f"backtest-{name}.csv", index=False)
    print(pd.DataFrame(rows).to_string())
    print(f"\nAll liquid stocks, equally weighted: {backtest.cagr(backtest.equal_weight(panel, start, end)):.2f}% a year")


if __name__ == "__main__":
    main()
