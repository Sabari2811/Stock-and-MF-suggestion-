# Stock suggestion engine

Suggests NSE stocks for **swing** trades (days to weeks) and **long-term** holding (months),
grouped by category, reviews each company's accounts, and tests its own rules on past data. It never places orders. For research and paper trading,
not investment advice.

## Run it

```
pip install -r requirements.txt
python -m stock_engine update                     # first run: 15 minutes or more, then quick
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
  analyst views.
- **Yahoo Finance** company accounts (`fundamentals.py`), refreshed weekly: about four yearly
  reports plus recent quarters. This is an unofficial address that may change or stop.
- **NSE bulk and block deals**, from the two files NSE posts each evening at about 6:45 PM IST.
  Each holds one day, so a missed day is lost.
- **INDstocks API** for 15-minute candles. Set `INDSTOCKS_TOKEN`; without it the 15-minute
  category is skipped.
- **Free web reports** for the news on each pick. Claude finds them after each run and writes a
  news file; the engine itself does not collect news, and news never changes the ranking.
- Downloads stay in `data/`, which git ignores. NSE describes this data as being for information
  and education; its website terms bar redistribution. Do not commit it.

Cleaning applied to NSE's history: split, bonus and demerger adjustment; joining renamed
symbols (ZOMATO to ETERNAL); dropping days where NSE returns a company's bond in place of its
share. Large bond issuers such as NTPC, PFC and REC lose much of 2022-24 this way, so they are
mostly missing from the backtest for those years.

Accounts are used only once a company had to publish them. Ratios are left blank when the
accounts predate the company's listing (the IPO changed its share count) or a demerger in the past
year (its profit still includes the business that left).

## Rules (`stock_engine/rules.py`)

Today's ideas come from every NSE share trading Rs 25 crore on a typical day (426 on 24 Dec 2026).
Backtests use a narrower list, because only that one can be rebuilt without hindsight: stocks among
the 50 most traded in at least three weekly snapshots over the previous year. No category takes a
company whose latest accounts show a loss.

| Category | A stock qualifies when |
|---|---|
| Price action | on daily or finished weekly candles: a breakout above a level touched twice, its retest, a double bottom, inverse head and shoulders, ascending triangle or bull flag (all on 1.5x volume, except the retest), or a bounce off support touched twice |
| Triangles and flags | two converging lines touched five times, or a sharp rise and a short rest, on daily, weekly or 15-minute candles (`chart_patterns.py`); listed when broken out on 1.5x volume or still forming |
| Cup and other patterns | cup and handle, saucer, double or triple bottom, inverse head and shoulders or falling wedge on daily or finished weekly candles (`base_patterns.py`); listed when broken out on 1.5x volume or still forming |
| Volume dry-up | 2.5x volume on an up day 4-10 sessions ago, then 3 days below 0.7x, last 4 closes within 1.5 ATR, above the 50-day average |
| 1-day breakout | highest close in 50 days on 1.5x volume, in an uptrend, beating NIFTY |
| 15-minute breakout | a 15-minute close above the last 5 sessions' high on 2x volume, still above at the close |
| Support bounce | touched a year-old floor or a rising 200-day average, then closed above the previous high |
| Pullback | uptrend, beating NIFTY, dipped to the 20-day average and turned up, RSI below 65 |
| Large deals | one client's net purchases reach Rs 10 crore in the last 5 sessions, leaving out transfers within one group |
| Momentum | top 15 by 12-month return (skipping the last month) divided by volatility |
| Undervalued | profit not falling, good return on equity, modest debt, cash generated, P/E below the median of its kind |

All but the last two are swing trades: buy the next open, stop 2 ATR below entry, trailed 3 ATR below the
highest close, out after 60 sessions. The three pattern categories differ: the stop sits under the pattern's level and they
sell at three times that risk. All but the 15-minute and large-deal ones need NIFTY above its 50-day average.
The last two are reviewed monthly and sold on leaving the top 30.

The **suggestions bar** names the three strongest momentum stocks among the most traded ones, the same list the
backtest uses. The one passing the most company checks is the first choice. Sell at a month end when a stock leaves
the top six. Requiring sound accounts returned 37.6% in 2023-24 but -7.2% in 2025-26, so it was dropped; both
periods have therefore been looked at, and neither is a clean test of the bar.

`analyst.py` then checks each pick: yearly and quarterly profit, return on equity, debt, cash flow,
P/E against the typical one, trend, and recent splits or bonuses. "Top picks" orders the listed
stocks by the share of checks passed. That ordering is a judgement, not a tested rule.

## Results, a year, after 0.22% cost per side

| | Jul 2023-Dec 2024 | 2025 to 24 Dec 2026 | Worst fall, 2025-26 |
|---|---|---|---|
| NIFTY ETF | 15.8% | 4.3% | -14.8% |
| Price action | 18.5% | 2.9% | -16.5% |
| Suggestions bar | 40.6% (11 sales) | 42.8% (11 sales) | -28.7% |
| Triangles and flags | -0.4% | -1.1% | -15.2% |
| Cup and other patterns | 4.3% | -4.3% | -12.8% |
| Volume dry-up | 27.2% | -9.2% | -23.7% |
| 1-day breakout | 13.9% | -7.6% | -30.3% |
| Support bounce | -0.5% | -4.0% | -23.2% |
| Pullback | 15.8% | 0.0% | -16.4% |
| Momentum | 40.2% | 8.3% | -22.0% |
| Undervalued | -6.1% (4 trades) | 2.6% | -16.7% |
| 15-minute breakout, large deals | not tested | not tested | |

Only momentum, and the suggestions bar built on it, beat NIFTY in 2025-26, with larger falls. **One stock made that
difference:** without CUPID, momentum returns -4.4% a year and the bar -4.2%. Every swing category lost to it. The rules
were not tuned on 2025-26, but that period has now been looked at, so tuning needs fresh data.
For price action, the target and the listing order were picked from five variants on the earlier period, so its
18.5% is flattering; 2025-26 was run afterwards, and once more after a bug fix (3.6% before it). Stocks with both a daily and a weekly pattern did no better.
Triangles and flags reuse the price-action exits untuned. Their test covers daily and weekly breakouts only, and they
are kept out of "Top picks". Cups and other bases use the same
exits, also untuned, and are kept out too. Rectangles were dropped after the earlier period and a bug in the inverse head and
shoulders was fixed after both had been seen. Cup and handle averaged +8.2% a trade before costs in 2023-24 (8 trades) and
+2.2% in 2025-26 (12), too few to rely on. INDstocks gives about five sessions of 15-minute candles, too few to test.
Tests cover the narrower stock list, not the smaller companies that now also appear.

## Dashboard

The page reads the picks from the database document `ideas/latest` and checked news from
`news/latest`: `{date, items: {SYMBOL: [{date, title, impact, url}]}}`, newest first, where
`impact` is positive, negative or neutral. Leave `url` out if no second source was found.

`dashboard/index.html` is the source of the paper-trading page on claude.ai. It needs the
`Indmoney MCP` connector and stores ideas and paper trades in the page's private database.
To refresh it, run `update` and `suggest`, then store `output/suggestions-DATE.json` as the document
`ideas/latest`. `data/ind_keys.json` maps each symbol to its IND Money id.
