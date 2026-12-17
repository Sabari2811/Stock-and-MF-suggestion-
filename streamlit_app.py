from __future__ import annotations

import os
from datetime import datetime, timezone

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.config import load_dotenv

load_dotenv()

from app.core.models import SignalAction, Sizing, Timeframe  # noqa: E402
from app.signals.trade_plan import plan_text  # noqa: E402
from app.paper.tracker import PaperBook, summarize  # noqa: E402
from app.data.errors import AuthError  # noqa: E402
from app.data.indstocks_provider import BSE_ONLY_MIN_RANGE_PCT, BSE_ONLY_MIN_TRADED_VALUE  # noqa: E402
from app.market.context import global_snapshot  # noqa: E402
from app.news.context import classify_headline, google_news  # noqa: E402
from app.services.scan import make_provider, run_scan  # noqa: E402
from app.technical.indicators import enrich  # noqa: E402

st.set_page_config(page_title="Indian Stock Intelligence", page_icon="📈", layout="wide")

ACTION_COLORS = {"BUY": "#1a7f37", "ACCUMULATE": "#2f81f7", "SELL": "#cf222e", "WATCH": "#9a6700", "NO_TRADE": "#6e7781"}
IST = "Asia/Kolkata"


def ist(ts) -> str:
    if ts is None:
        return "—"
    return pd.Timestamp(ts).tz_convert(IST).strftime("%d %b %Y, %H:%M IST")


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Scanner")
    token_present = bool(os.getenv("INDSTOCKS_TOKEN"))
    sources = (["INDstocks"] if token_present else []) + ["Yahoo", "Demo"]
    default_source = os.getenv("STOCK_PROVIDER", "").strip().lower()
    default_idx = next((i for i, s in enumerate(sources) if s.lower() == default_source), 0)
    provider_name = st.selectbox("Data source", sources, index=default_idx)
    if provider_name == "INDstocks":
        st.success("INDstocks live data: token configured")
    elif provider_name == "Yahoo":
        st.warning("Yahoo fallback: fixed ~50-stock list, delayed data, no sectors or BSE-only discovery.")
        if not token_present:
            st.caption("Set INDSTOCKS_TOKEN in your environment to use the live INDstocks feed.")
    else:
        st.info("Demo mode: synthetic prices for trying the app offline. Not real market data.")

    mode = st.radio("Mode", ["Intraday", "Swing"], index=1, horizontal=True, key="mode")
    exchange = st.selectbox("Universe", ["NSE", "BSE", "NSE+BSE"], index=0, key="universe")
    max_stocks = st.slider("Stocks to scan", 5, 100, 25)

    include_bse_only = True
    min_tv_cr, min_range = BSE_ONLY_MIN_TRADED_VALUE / 1e7, BSE_ONLY_MIN_RANGE_PCT
    if exchange == "NSE+BSE":
        include_bse_only = st.checkbox("Add high-volume, volatile BSE-only stocks", value=True)
        if include_bse_only:
            min_tv_cr = st.number_input("BSE-only: min traded value today (₹ crore)", 0.5, 500.0, float(min_tv_cr), 0.5)
            min_range = st.number_input("BSE-only: min day range (%)", 0.5, 20.0, float(min_range), 0.5)

    st.subheader("Position sizing")
    capital = st.number_input("Trading capital (₹)", key="capital", min_value=0, value=int(os.getenv("TRADING_CAPITAL", "0") or 0), step=10_000,
                              help="0 = don't size. Used only to compute quantities; nothing is traded.")
    risk_pct = st.number_input("Risk per trade (% of capital)", 0.1, 5.0, 1.0, 0.1, disabled=capital <= 0)
    max_pos_pct = st.number_input("Max one position (% of capital)", 1.0, 100.0, 25.0, 1.0, disabled=capital <= 0)

    closed_only = st.checkbox("Use closed candles only", value=True, help="Ignore the still-forming candle so signals don't flicker.")
    with_news = st.checkbox("Stock-specific news for actionable names", value=True)
    paper_on = st.checkbox("Paper-trade the signals", key="paper", value=True, disabled=capital <= 0,
                           help="Logs each new BUY/SELL/ACCUMULATE with its sized plan and tracks P&L on live candles. No orders are placed.")
    auto = st.checkbox("Auto refresh", value=False)
    refresh = st.number_input("Refresh every (seconds)", min_value=30, max_value=3600, value=120, step=30, disabled=not auto)
    if st.button("Refresh now", width="stretch"):
        st.cache_data.clear()
    st.caption("Periodic refresh, not tick-by-tick streaming. Research only; no orders are placed.")


@st.cache_data(ttl=60, show_spinner=False)
def cached_scan(provider: str, exchange: str, mode: str, limit: int, include_bse_only: bool, min_tv_cr: float, min_range: float, closed_only: bool, with_news: bool,
                capital: float = 0, risk_pct: float = 1.0, max_pos_pct: float = 25.0):
    p = make_provider(provider)
    kwargs = {}
    if provider == "INDstocks":
        kwargs = {"bse_only_min_traded_value": min_tv_cr * 1e7, "bse_only_min_range_pct": min_range}
    tf = Timeframe.INTRADAY if mode == "Intraday" else Timeframe.SWING
    sizing = Sizing(capital=capital, risk_pct=risk_pct, max_position_pct=max_pos_pct) if capital > 0 else None
    return run_scan(p, exchange, tf, limit, include_bse_only, closed_only, with_news, sizing=sizing, **kwargs)


@st.cache_data(ttl=300, show_spinner=False)
def cached_global() -> pd.DataFrame:
    return global_snapshot(None, include_global=True)


@st.cache_data(ttl=600, show_spinner=False)
def cached_market_news() -> list[dict]:
    return google_news("India stock market NSE Sensex Nifty", 12, max_age_days=2)


def chart(symbol: str, candles: pd.DataFrame, signal, timeframe: str) -> go.Figure:
    x = enrich(candles, timeframe).tail(120)
    idx = x.index.tz_convert(IST)
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=idx, open=x.open, high=x.high, low=x.low, close=x.close, name=symbol))
    for col, color in (("ema9", "#2f81f7"), ("ema21", "#bf8700"), ("ema50", "#8250df")):
        fig.add_trace(go.Scatter(x=idx, y=x[col], name=col.upper(), line=dict(width=1.2, color=color)))
    if timeframe == "intraday":
        fig.add_trace(go.Scatter(x=idx, y=x["vwap"], name="VWAP (daily)", line=dict(width=1.2, dash="dot", color="#57606a")))
    r = signal.risk
    for label, value, color in (("Entry low", r.entry_low, "#57606a"), ("Entry high", r.entry_high, "#57606a"),
                                ("Stop-loss", r.stop_loss, "#cf222e"), ("Target 1", r.target_1, "#1a7f37"), ("Target 2", r.target_2, "#1a7f37")):
        if value:
            fig.add_hline(y=value, line_dash="dash", line_color=color, annotation_text=f"{label} {value:,.2f}", annotation_position="right")
    fig.update_layout(height=520, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h"))
    if timeframe == "intraday":
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"]), dict(bounds=[15.5, 9.25], pattern="hour")])
    else:
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    return fig


@st.cache_data(ttl=60, show_spinner=False)
def cached_paper_book(provider: str, day: str, n_signals: int, bucket: int) -> pd.DataFrame:
    """Replay the day's paper trades; re-run when signals are added or each minute."""
    return PaperBook(day).evaluate(make_provider(provider))


def render_paper(result, provider_name: str, enabled: bool):
    if provider_name == "Demo":
        st.info("Paper trading runs on live data only. Switch the data source to INDstocks.")
        return
    book = PaperBook()
    if enabled:
        added = book.record(result)
        if added:
            st.toast(f"Paper book: {added} new trade(s) logged")
    elif not book.signals:
        st.info("Set a trading capital and tick 'Paper-trade the signals' in the sidebar to start a paper book.")
        return
    if not book.signals:
        st.info("No tradeable signals yet today. New Swing BUY/ACCUMULATE signals are logged automatically (Intraday only if PAPER_MODES includes it).")
        return
    bucket = int(datetime.now(timezone.utc).timestamp() // 60)
    with st.spinner("Replaying paper trades on live candles…"):
        df = cached_paper_book(provider_name, book.day, len(book.signals), bucket)
    s = summarize(df)
    c = st.columns(5)
    c[0].metric("Net P&L today (after costs)", f"₹{s['net']:,.0f}")
    c[1].metric("Realised", f"₹{s['realised']:,.0f}", f"{s['wins']} won · {s['losses']} lost", delta_color="off")
    c[2].metric("Open (marked to market)", f"₹{s['unrealised']:,.0f}", f"{s['open']} open", delta_color="off")
    c[3].metric("Intraday", f"₹{s['by_mode'].get('INTRADAY', 0):,.0f}")
    c[4].metric("Swing", f"₹{s['by_mode'].get('SWING', 0):,.0f}")
    closed = df[df["status"] == "closed"].dropna(subset=["exit_time"]).sort_values("exit_time")
    if not closed.empty:
        curve = closed.groupby("exit_time")["net_pnl"].sum().cumsum()
        curve = pd.concat([pd.Series({"09:15": 0.0}), curve])  # start the day at zero
        fig = go.Figure(go.Scatter(x=curve.index, y=curve.values, mode="lines+markers", line_shape="hv", line_color="#2f81f7"))
        fig.update_layout(height=220, margin=dict(l=10, r=10, t=30, b=10), title="Realised P&L through the day (₹, IST)", yaxis_tickformat=",.0f")
        st.plotly_chart(fig, width="stretch")
    status_color = {"closed": "#57606a", "open": "#2f81f7"}
    cols = ["time_ist", "mode", "symbol", "action", "qty", "entry_fill", "stop", "t1", "t2", "last", "status", "exit_reason", "exit_time", "t1_hit", "net_pnl", "bars"]
    st.dataframe(
        df[cols].style.map(lambda v: f"color: {'#1a7f37' if v > 0 else '#cf222e' if v < 0 else 'inherit'}; font-weight: 600"
                           if isinstance(v, (int, float)) and pd.notna(v) else "", subset=["net_pnl"])
                      .map(lambda v: f"color: {status_color.get(v, '#6e7781')}", subset=["status"]),
        width="stretch", hide_index=True,
        column_config={
            "time_ist": "signal (IST)", "entry_fill": st.column_config.NumberColumn("filled at", format="%.2f"),
            **{k: st.column_config.NumberColumn(format="%.2f") for k in ("stop", "t1", "t2", "last")},
            "net_pnl": st.column_config.NumberColumn("net ₹ P&L", format="%.0f"), "exit_time": "exit (IST)", "t1_hit": "T1 hit",
        },
    )
    st.caption(
        f"{s['signals']} signals logged today · costs ₹{s['costs']:,.0f} · capital and risk from the sidebar at the time of each signal. "
        "Replayed on 1-minute candles after each signal (15-minute if unavailable; see 'bars'): 50% booked at Target 1, stop to entry, trailing stop, "
        "Intraday squared off at 15:20. Swing trades show today's mark-to-market. Paper results only; no orders are placed."
    )


def render():
    st.title("📈 Indian Stock Intelligence")
    st.caption("NSE/BSE intraday and swing research. Signals are evidence-ranked, not guaranteed returns.")

    tf_key = "intraday" if mode == "Intraday" else "swing"
    try:
        with st.spinner(f"Scanning {max_stocks} {exchange} stocks via {provider_name}…"):
            result = cached_scan(provider_name, exchange, mode, max_stocks, include_bse_only, min_tv_cr, min_range, closed_only, with_news,
                                 float(capital), float(risk_pct), float(max_pos_pct))
    except AuthError as exc:
        st.error(f"INDstocks rejected the token: {exc}")
        st.stop()
    except Exception as exc:
        st.error(f"Scan failed: {type(exc).__name__}: {exc}")
        st.stop()

    ctx, diag = result.context, result.diagnostics
    idx = result.indices.set_index("name") if not result.indices.empty else pd.DataFrame()

    cols = st.columns(5)
    cols[0].metric("Market regime", ctx.regime.value if ctx.source != "unknown" else "UNKNOWN")
    for col, name, fmt in ((cols[1], "NIFTY 50", "{:,.2f}"), (cols[2], "NIFTY BANK", "{:,.2f}"), (cols[3], "INDIA VIX", "{:.2f}")):
        if not idx.empty and name in idx.index:
            col.metric(name, fmt.format(idx.loc[name, "price"]), f"{idx.loc[name, 'change_pct']:+.2f}%")
        else:
            col.metric(name, "—")
    age = diag.get("data_age_minutes")
    cols[4].metric("Newest candle", ist(diag.get("newest_candle_utc")).split(",")[0] if diag.get("newest_candle_utc") else "—",
                   f"{age:.0f} min old" if age is not None else None, delta_color="off")
    st.caption(
        f"Regime inputs: {'; '.join(ctx.regime_reasons)} · Index source: {ctx.source} · "
        f"Scanned at {ist(diag['generated_at'])} · newest candle {ist(diag.get('newest_candle_utc'))}"
    )
    if ctx.regime.value == "HIGH_RISK":
        st.error("High-risk market regime: the engine returns NO_TRADE for fresh positions.")
    if result.provider == "Demo":
        st.warning("Demo data: synthetic prices, not the real market.")

    tabs = st.tabs(["Signals", "Paper trades", "Chart & reasons", "Sectors", "BSE-only picks", "Market & news", "Diagnostics"])
    table = result.table()

    with tabs[0]:
        counts = table["signal"].value_counts() if not table.empty else pd.Series(dtype=int)
        c = st.columns(5)
        for i, action in enumerate(["BUY", "ACCUMULATE", "SELL", "WATCH", "NO_TRADE"]):
            c[i].metric(action, int(counts.get(action, 0)))
        if table.empty:
            st.warning("No candidates returned. See Diagnostics for provider errors.")
        else:
            show = table.copy()
            if capital <= 0:
                show = show.drop(columns=["qty", "at_risk"])
            if mode == "Swing":
                show["last_candle_ist"] = show["last_candle_ist"].str.slice(0, 6)
            st.dataframe(
                show.style.map(lambda v: f"color: {ACTION_COLORS.get(v, 'inherit')}; font-weight: 600", subset=["signal"]),
                width="stretch",
                hide_index=True,
                column_config={
                    "score": st.column_config.ProgressColumn("score", min_value=0, max_value=100, format="%.0f"),
                    "confidence": st.column_config.NumberColumn(format="%.0f"),
                    **{c: st.column_config.NumberColumn(format="%.2f") for c in ("price", "entry_low", "entry_high", "stop_loss", "target1", "target2")},
                    "rsi": st.column_config.NumberColumn(format="%.0f"),
                    "rel_strength": st.column_config.NumberColumn("rel strength", format="%.0f"),
                    "sector_score": st.column_config.NumberColumn("sector", format="%.0f"),
                    "rel_volume": st.column_config.NumberColumn("rel vol", format="%.2fx"),
                    "risk_reward": st.column_config.NumberColumn("R:R (T1)", format="%.1f"),
                    "qty": st.column_config.NumberColumn("qty", format="%d"),
                    "at_risk": st.column_config.NumberColumn("₹ at risk", format="%.0f"),
                    "last_candle_ist": "last candle",
                },
            )
            st.caption(
                "Score blends technicals 55%, relative strength vs NIFTY 15%, sector breadth 15%, market regime 10%, news 5%. "
                "Missing inputs are dropped, not guessed. BUY/SELL also need trend alignment and above-normal volume."
            )

    with tabs[1]:
        render_paper(result, provider_name, paper_on and capital > 0)

    with tabs[2]:
        if not result.signals:
            st.info("Nothing to chart yet.")
        else:
            options = [f"{s.symbol} · {s.action.value} · {s.score:.0f}" for s in result.signals]
            pick = st.selectbox("Stock", options)
            sig = result.signals[options.index(pick)]
            left, right = st.columns([3, 2])
            with left:
                st.plotly_chart(chart(sig.symbol, result.candles[sig.symbol], sig, tf_key), width="stretch")
            with right:
                st.markdown(f"### {sig.symbol} <span style='color:{ACTION_COLORS[sig.action.value]}'>{sig.action.value}</span>", unsafe_allow_html=True)
                st.caption(f"{sig.listing} · {sig.sector or 'sector n/a'} · last candle {ist(sig.last_candle)}")
                steps = plan_text(sig.risk, sig.action, sig.timeframe)
                if steps:
                    st.markdown("**Trade plan**")
                    for i, t in enumerate(steps, 1):
                        st.markdown(f"{i}. {t}")
                st.markdown("**Why**")
                for r in sig.reasons:
                    st.markdown(f"- {r}")
                if sig.invalidation:
                    st.markdown("**Invalidation**")
                    for r in sig.invalidation:
                        st.markdown(f"- {r}")
                st.markdown("**Score components**")
                st.dataframe(pd.DataFrame([sig.components]).T.rename(columns={0: "0-100"}), width="stretch")
                items = (result.news.get(sig.symbol) or {}).get("items") or []
                if items:
                    st.markdown("**Recent company news**")
                    for n in items:
                        st.markdown(f"- `{n['impact']}` [{n['title']}]({n['link']}) · {ist(n['published'])}")
                elif with_news and sig.action in (SignalAction.BUY, SignalAction.SELL, SignalAction.ACCUMULATE):
                    st.caption("No recent company-specific headlines found (or the news feed is unreachable).")

    with tabs[3]:
        if result.sectors.empty:
            st.info("Sector breadth needs the INDstocks universe (Yahoo fallback has no sector data).")
        else:
            st.caption("Breadth across every quoted stock in the universe, not just the scan list.")
            fig = go.Figure(go.Bar(x=result.sectors["score"], y=result.sectors["sector"], orientation="h",
                                   marker_color=["#1a7f37" if s >= 55 else "#cf222e" if s <= 45 else "#9a6700" for s in result.sectors["score"]]))
            fig.update_layout(height=max(300, 22 * len(result.sectors)), margin=dict(l=10, r=10, t=10, b=10), yaxis=dict(autorange="reversed"))
            a, b = st.columns([3, 2])
            a.plotly_chart(fig, width="stretch")
            b.dataframe(result.sectors, width="stretch", hide_index=True)

    with tabs[4]:
        st.caption(
            "Companies listed only on BSE (no NSE listing by ISIN) that traded at least "
            f"₹{min_tv_cr:g} crore today and moved at least {min_range:g}% high-to-low. "
            "Intraday mode skips trade-to-trade groups (T, XT, Z) because they are delivery-only."
        )
        if exchange != "NSE+BSE":
            st.info("Switch the universe to NSE+BSE to add these to the scan.")
        bse = result.bse_only
        if bse is None or bse.empty:
            st.info("No BSE-only stock meets the filter right now.")
        else:
            cols_ = [c for c in ["symbol", "name", "sector", "price", "change_pct", "range_pct", "traded_value"] if c in bse]
            view = bse[cols_].copy()
            if "traded_value" in view:
                view["traded_value"] = (view["traded_value"] / 1e7).round(2)
                view = view.rename(columns={"traded_value": "traded ₹ cr"})
            st.dataframe(view, width="stretch", hide_index=True, column_config={
                "price": st.column_config.NumberColumn(format="%.2f"),
                "change_pct": st.column_config.NumberColumn("change %", format="%.2f"),
                "range_pct": st.column_config.NumberColumn("day range %", format="%.2f"),
            })

    with tabs[5]:
        st.subheader("Indian indices")
        st.dataframe(result.indices, width="stretch", hide_index=True)
        st.subheader("Global markets (Yahoo)")
        g = cached_global()
        if g.empty:
            st.info("Global market data unavailable right now.")
        else:
            st.dataframe(g.sort_values("change_pct", ascending=False), width="stretch", hide_index=True)
        st.subheader("Market news")
        news = cached_market_news()
        if news:
            st.dataframe(
                pd.DataFrame([{"published": ist(n["published"]), "impact": classify_headline(n["title"]), "title": n["title"], "link": n["link"]} for n in news]),
                width="stretch", hide_index=True, column_config={"link": st.column_config.LinkColumn()},
            )
        else:
            st.info("News feed unavailable right now.")

    with tabs[6]:
        d = {k: v for k, v in diag.items() if k != "failures"}
        a, b, c, e = st.columns(4)
        a.metric("Requested", d["requested"])
        b.metric("Returned", d["returned"])
        c.metric("Skipped/failed", d["failed"])
        e.metric("Scan time", f"{d['total_seconds']:.1f}s")
        if d.get("api"):
            st.caption(f"API calls {d['api']['calls']} · retries {d['api']['retries']} · failures {d['api']['failures']} · avg latency {d['api']['avg_latency_ms']} ms")
        if diag["failures"]:
            st.dataframe(pd.DataFrame(diag["failures"]), width="stretch", hide_index=True)
        st.json(d, expanded=False)

    st.divider()
    st.caption("⚠️ Validate liquidity, spread, corporate actions, news and execution conditions before trading. Never treat a score as a guarantee.")


if auto:
    st.fragment(run_every=int(refresh))(render)()
else:
    render()
