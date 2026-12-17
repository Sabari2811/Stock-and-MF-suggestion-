"""Scan the paper-traded modes (PAPER_MODES, default Swing only) once and update today's paper book (for a scheduler/cron).

    python -m app.paper.run_day            # writes to $PAPER_DIR (default ./paper_trades)
"""
from __future__ import annotations

import argparse

from app.config import load_dotenv
from app.core.models import Sizing, Timeframe
from app.paper.tracker import PaperBook, paper_modes, summarize
from app.services.scan import make_provider, provider_name_from_env, run_scan


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exchange", default="NSE+BSE")
    ap.add_argument("--stocks", type=int, default=25)
    ap.add_argument("--capital", type=float, default=1_000_000)
    ap.add_argument("--risk-pct", type=float, default=1.0)
    ap.add_argument("--max-position-pct", type=float, default=25.0)
    args = ap.parse_args(argv)
    load_dotenv()
    provider = make_provider(provider_name_from_env())
    sizing = Sizing(capital=args.capital, risk_pct=args.risk_pct, max_position_pct=args.max_position_pct)
    book = PaperBook()
    for tf in sorted(paper_modes(), key=lambda t: t.value):
        result = run_scan(provider, args.exchange, tf, args.stocks, sizing=sizing)
        print(f"{tf.value}: {book.record(result)} new paper trade(s)")
    df = book.evaluate(provider)
    df.to_csv(book.dir / f"tracker_{book.day}.csv", index=False)
    s = summarize(df)
    print(f"net ₹{s['net']:,.0f} (realised ₹{s['realised']:,.0f}, open ₹{s['unrealised']:,.0f}); {s['closed']} closed, {s['open']} open")


if __name__ == "__main__":
    main()
