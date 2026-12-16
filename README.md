# Indian Stock Intelligence

NSE/BSE stock research dashboard with Intraday and Swing scanners. It ranks
evidence into **BUY / ACCUMULATE / SELL / WATCH / NO_TRADE** with an entry
zone, stop-loss and two targets, and explains every call. It is read-only:
it never places orders and never promises returns. Mutual funds are out of
scope for this phase.

## What it does

1. **Universe**: pulls the INDstocks instrument master, keeps real common
   stock (drops ETFs, bonds, G-secs, SME and test symbols) and ranks by
   today's traded value.
   * `NSE` or `BSE`: top N on that exchange.
   * `NSE+BSE`: NSE leaders plus **BSE-only** companies (no NSE listing by
     ISIN) that traded at least ₹2 crore today and moved at least 3%
     high-to-low (both adjustable). Dual-listed names are scanned once.
   * Intraday skips trade-to-trade groups (NSE `BE`, BSE `T`/`XT`/`Z`) because
     they are delivery-only.
2. **Candles**: 15-minute (Intraday) or daily (Swing), fetched 4 at a time with
   request pacing, retries/backoff and caching. The still-forming candle is
   ignored by default.
3. **Indicators**: EMA 9/21/50, RSI 14, ATR 14, VWAP that resets each IST
   session, time-of-day relative volume, 20-bar return and breakout levels
   (shifted, no look-ahead).
4. **One signal engine** (`app/signals/engine.py`) used by the dashboard, the
   API and the tests:
   * Score = technicals 55% + relative strength vs NIFTY 15% + sector breadth
     15% + market regime 10% + stock news 5%. Missing inputs are listed and
     dropped from the weighting, never guessed.
   * BUY/SELL need trend alignment and above-normal volume.
   * Market regime (NIFTY change, India VIX, NIFTY vs 20-day EMA) gates trades:
     HIGH_RISK -> NO_TRADE; bearish markets block weak longs; bullish markets
     block shorts.
   * Stocks locked at the upper/lower circuit -> NO_TRADE.
   * Entry, stop-loss and targets are ATR-based, directional, and the
     risk/reward is computed.
5. **Trade management** (`app/signals/trade_plan.py`), applied to every
   BUY / SELL / ACCUMULATE:
   * Book 50% at Target 1 and move the stop on the rest to the entry price.
   * Then trail the stop 1x ATR (Intraday) or 2x ATR (Swing) behind the best
     close; exit the rest at Target 2.
   * Intraday: square off by 15:20 IST. Swing: exit if Target 1 isn't hit
     within 10 sessions (20 for ACCUMULATE); close the trailing half after 20
     more sessions.
   * ACCUMULATE enters in 3 equal parts across the entry zone.
   * Position sizing (enter your capital in the sidebar or `capital=` on the
     API): quantity = capital x risk % / (entry - stop), capped at 25% of
     capital per position by default. No leverage.
   * `simulate()` replays a plan bar by bar with exactly these rules (stop is
     checked before targets inside a bar) and is covered by tests.
6. **Dashboard**: signals table, chart with levels and reasons, sector
   breadth, BSE-only picks, indices/global/news, and diagnostics (calls,
   retries, failures by category, data age).

## Run in VS Code (Windows)

```powershell
git clone https://github.com/Sabari2811/Stock-and-MF-suggestion-.git
cd Stock-and-MF-suggestion-
git checkout feature/stabilize-data-and-unify-engine   # until merged to main

# Reuse your existing venv if you have one; otherwise:
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

copy .env.example .env     # then put your NEW INDstocks token in .env
pytest -q
streamlit run streamlit_app.py
```

Open http://localhost:8501. In VS Code, the Run and Debug panel has
ready-made launchers: **Dashboard (Streamlit)**, **Dashboard (Demo data,
offline)** and **API (FastAPI)** (`.vscode/launch.json`). The Testing panel
runs pytest.

Without a token the app falls back to Yahoo (fixed ~50-stock list, no sectors,
no BSE-only discovery). Choose **Demo** in the sidebar to try the UI with
synthetic prices.

## API

```powershell
uvicorn app.main:app --reload
```

* `GET /api/v1/signals/INTRADAY?exchange=NSE&limit=25`
* `GET /api/v1/signals/SWING?exchange=NSE%2BBSE`
* `GET /api/v1/market/context`

The API calls the same `run_scan` pipeline as the dashboard, so both agree.

## Backtest

```powershell
python -m app.backtest.run --mode swing --stocks 50 --years 3 --capital 1000000
python -m app.backtest.run --mode intraday --stocks 30 --months 6
```

Walk-forward replay of the same engine and trade rules on INDstocks history:
signals at a candle's close, entries on later candles, 50% at Target 1,
breakeven + trailing stop, time limits, position sizing, a capital limit, and
flat costs + slippage. Writes trades, equity and a summary to
`backtest_output/`. Limits: today's universe (survivorship bias), no
historical sector/circuit/news inputs, touch-based fills.

## Tests

`pytest -q` runs offline: INDstocks calls are mocked, and the dashboard is
exercised with Streamlit's AppTest on demo data. CI runs the same on every
push (`.github/workflows/test.yml`).

## Data notes

* INDstocks quotes and candles are good for research, but this is periodic
  refresh, not tick streaming.
* Measured on 16 Dec 2026: building the full NSE+BSE liquidity universe
  (~6,700 quotes) takes about 9-11 s cold, then it is cached for 5 minutes.
  More than ~4 requests/second draws HTTP 429, so requests are paced
  (`INDSTOCKS_MAX_RPS`).
* Validate liquidity, spread, corporate actions and costs before acting on
  any signal.
