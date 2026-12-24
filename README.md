# Stock suggestion engine

Suggests NSE stocks for **swing** trades (days to weeks) and **long-term** holding (months),
and tests its own rules on past data. It never places orders. For research and paper trading,
not investment advice.

## Run it

```
pip install -r requirements.txt
python -m stock_engine update                     # first run: about 15 minutes, then quick
python -m stock_engine suggest --capital 500000   # today's ideas; also logs them on paper
python -m stock_engine track                      # how past swing ideas worked out
python -m stock_engine backtest --start 2023-01-01
pytest -q
```

## Data

- **NSE's official MCP servers**, no login needed. `.mcp.json` installs both in Claude Code:
  `nse-bhavcopy` (daily history, five years) and `nse-cm-market` (current day). The engine
  reads the first one directly.
- **IND Money connector**, used by the dashboard inside Claude for live prices, bids, news and
  analyst views. `suggest --context notes.json` adds the same views to the command-line list.
- Downloads stay in `data/`, which git ignores. NSE describes this data as being for information
  and education; its website terms bar redistribution. Do not commit it.

Cleaning applied to NSE's history: split, bonus and demerger adjustment; joining renamed
symbols (ZOMATO to ETERNAL); dropping days where NSE returns a company's bond in place of its
share. Large bond issuers such as NTPC, PFC and REC lose much of 2022-24 this way, so they are
mostly missing from the backtest for those years.

## Rules (`stock_engine/rules.py`)

- **Universe:** stocks among the 50 most traded in at least three weekly snapshots over the past
  year, trading Rs 25 crore a day. Built from what was known on each date, so the test has no
  hindsight about which stocks became popular.
- **Swing:** NIFTY above its 50-day average; stock in an uptrend and beating NIFTY; dips to its
  20-day average, then closes above the previous high with RSI below 65. Buy next open. Stop
  2 ATR below entry, trailed 3 ATR below the highest close; out after 60 sessions.
- **Long term:** top 15 by 12-month return (skipping the last month) divided by volatility,
  above the 200-day average. Reviewed monthly; sold on leaving the top 30. No new buys while
  NIFTY is below its 200-day average.

## Results, after 0.22% cost per side

| | Swing | Long term | NIFTY ETF |
|---|---|---|---|
| 2023-24, used to choose the rules | 15.7% a year | 50.4% a year | 15.2% a year |
| **2025-26, not used to choose** | **4.5% a year** | **9.8% a year** | **4.3% a year** |
| Worst fall, 2025-26 | -14.7% | -20.5% | -14.8% |

The swing rules have shown no edge over simply holding NIFTY. Long term did better on unseen
data, but that is one two-year window, with larger falls than NIFTY (-32% at worst over
2023-26). Neither uses company financials: no source for them is connected yet.

## Dashboard

`dashboard/index.html` is the source of the paper-trading page on claude.ai. It needs the
`Indmoney MCP` connector and stores ideas and paper trades in the page's private database.
