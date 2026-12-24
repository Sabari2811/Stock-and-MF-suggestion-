import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from stock_engine import backtest, panel, store, strategies, suggest, universe
from stock_engine.nse_mcp import NseClient, NseError
from stock_engine.panel import Panel
from stock_engine.strategies import LongTermRules, SwingRules

DAYS = pd.bdate_range("2023-01-02", periods=420)


def make_panel(closes: dict, benchmark=None, **overrides) -> Panel:
    c = pd.DataFrame(closes, index=DAYS[: len(next(iter(closes.values())))]).astype(float)
    f = dict(open=c.copy(), high=c * 1.01, low=c * 0.99, close=c, volume=c * 0 + 1e6, value=c * 0 + 1e9,
             member=c.notna())
    f |= overrides
    bench = pd.Series(np.linspace(100, 130, len(c)) if benchmark is None else benchmark, index=c.index)
    return Panel(**f, benchmark=bench)


def bars(symbol, closes, start="2024-01-01", opens=None):
    d = pd.bdate_range(start, periods=len(closes))
    c = pd.Series(closes, dtype=float)
    return pd.DataFrame({
        "symbol": symbol, "date": d, "series": "EQ", "open": opens or c, "high": c, "low": c, "close": c,
        "prev_close": c.shift(1).fillna(c.iloc[0]), "volume": 100.0, "value": 1e9})


def action(symbol, day, purpose, factor=1.0):
    return pd.DataFrame([{"symbol": symbol, "ex_date": pd.Timestamp(day), "type": "X", "purpose": purpose, "factor": factor}])


# Data -------------------------------------------------------------------------
def test_bonus_is_back_adjusted():
    out, warnings = panel.adjust(bars("A", [100, 102, 51, 52]), action("A", "2024-01-03", "Bonus 1:1", 0.5))
    assert out["close"].tolist() == [50, 51, 51, 52]
    assert out["volume"].tolist() == [200, 200, 100, 100]
    assert not warnings


def test_demerger_uses_the_opening_price():
    out, warnings = panel.adjust(bars("A", [100, 100, 61, 62], opens=[100, 100, 60, 61]), action("A", "2024-01-03", "Demerger"))
    assert out["close"].tolist() == [60, 60, 61, 62]
    assert not warnings


def test_action_that_does_not_match_prices_is_reported_not_applied():
    out, warnings = panel.adjust(bars("A", [100, 100, 101]), action("A", "2024-01-03", "Bonus 1:1", 0.5))
    assert out["close"].tolist() == [100, 100, 101]
    assert "does not match" in warnings[0]


def test_unlisted_split_is_adjusted_and_flagged():
    out, warnings = panel.adjust(bars("A", [100, 100, 50]), action("B", "2024-01-03", "x"))
    assert out["close"].tolist() == [50, 50, 50]
    assert "no listed corporate action" in warnings[0]


def test_split_and_bonus_on_one_day_multiply():
    both = pd.concat([action("A", "2024-01-03", "Bonus 4:1", 0.2), action("A", "2024-01-03", "Split", 0.5)])
    out, warnings = panel.adjust(bars("A", [100, 100, 10]), both)
    assert out["close"].tolist() == [10, 10, 10] and not warnings


def test_bond_rows_are_ignored():
    s = store.Store(":memory:")
    row = dict(open=1, high=1, low=1, close=1, prevClose=1, volume=1, totalTradedValue=1)
    s.save_bars("NTPC", [row | {"date": "2024-01-01", "series": "EQ"}, row | {"date": "2024-01-02", "series": "ND"}], "", "")
    assert s.bars()["series"].tolist() == ["EQ"]


def test_short_gaps_are_filled_but_not_tradable():
    c = pd.DataFrame({"A": [1, np.nan, 3]})
    wide = {f: c.copy() for f in panel.FIELDS}
    panel.fill_short_gaps(wide)
    assert wide["close"]["A"].tolist() == [1, 1, 3]
    assert np.isnan(wide["open"]["A"][1])


def test_renamed_symbol_is_joined():
    old, new = bars("ZOMATO", [10, 11, 12]), bars("ETERNAL", [13, 14], start="2024-01-04")
    new.loc[0, "prev_close"] = 12.0
    assert panel.find_renames(pd.concat([old, new])) == {"ZOMATO": "ETERNAL"}


def test_membership_uses_no_future_information():
    weeks = pd.date_range("2023-01-04", periods=3, freq="28D")
    leaders = pd.DataFrame({"date": weeks, "symbol": "A", "value": 1.0})
    ((joined, left),) = universe.membership(leaders)["A"]
    assert joined == weeks[2]  # not before the third appearance
    assert left == weeks[0] + universe.WINDOW


def test_funds_are_not_stocks():
    names = ["SILVERBEES", "TATSILV", "HDFCGOLD", "LIQUIDCASE", "GOLDIAM", "SKYGOLD"]
    leaders = pd.DataFrame([{"date": d, "symbol": n, "value": 1.0} for n in names for d in DAYS[:3]])
    assert set(universe.membership(leaders)) == {"GOLDIAM", "SKYGOLD"}


def test_update_is_incremental_and_reports_errors():
    class Fake:
        calls = []
        def call(self, url, tool, **a):
            self.calls.append((tool, a))
            if tool == "get_top_by_volume":
                return {"date": a["date"], "stocks": [{"symbol": "A", "traded_value": 1, "series": "EQ"}]}
            if tool == "get_corporate_actions":
                return {"actions": []}
            return {"data": [dict(date=a["endDate"], series="EQ", open=1, high=1, low=1, close=1, prevClose=1, volume=1, totalTradedValue=1)]}
    s, fake = store.Store(":memory:"), Fake()
    store.update(s, fake, date(2024, 1, 1), date(2024, 12, 31), log=lambda m: None)
    full = len(fake.calls)
    fake.calls.clear()
    store.update(s, fake, date(2024, 1, 1), date(2024, 12, 31), log=lambda m: None)
    assert len(fake.calls) < full / 5
    fake.call = lambda *a, **k: {"error": "backend down"}
    with pytest.raises(NseError):
        store._history(fake, "A", date(2024, 1, 1), date(2024, 1, 5))


def test_client_retries_then_raises(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    c = NseClient(max_per_second=1000, retries=2)
    replies = []
    class R:
        def __init__(self, code, body): self.status_code, self.body = code, body
        def json(self): return self.body
    class S:
        def post(self, *a, **k): return replies.pop(0)
    c._local.session = S()
    ok = {"result": {"content": [{"text": json.dumps({"x": 1})}], "isError": False}}
    replies[:] = [R(503, None), R(200, ok)]
    assert c.call("u", "t") == {"x": 1}
    replies[:] = [R(503, None)] * 3
    with pytest.raises(NseError):
        c.call("u", "t")
    replies[:] = [R(200, {"result": {"content": [{"text": "NullPointer"}], "isError": True}})]
    with pytest.raises(NseError):
        c.call("u", "t")


# Strategies -------------------------------------------------------------------
def random_panel(n=6, seed=1):
    rng = np.random.default_rng(seed)
    closes = {f"S{i}": 100 * np.exp(np.cumsum(rng.normal(0.001, 0.02, len(DAYS)))) for i in range(n)}
    p = make_panel(closes)
    p.volume = pd.DataFrame(rng.uniform(5e5, 3e6, p.close.shape), index=p.close.index, columns=p.close.columns)
    return p


@pytest.mark.parametrize("setup", ["breakout", "pullback"])
def test_signals_do_not_change_when_the_future_is_removed(setup):
    p = random_panel()
    cut = 330
    short = Panel(**{f: getattr(p, f).iloc[:cut] for f in panel.FIELDS + ["member", "benchmark"]})
    rules = SwingRules(setup=setup)
    full = strategies.swing_signals(p, rules).entry
    assert full.to_numpy().any()
    pd.testing.assert_frame_equal(full.iloc[:cut], strategies.swing_signals(short, rules).entry)
    lt = LongTermRules()
    pd.testing.assert_frame_equal(
        strategies.long_term_scores(p, lt).iloc[:cut], strategies.long_term_scores(short, lt))


# Backtest ---------------------------------------------------------------------
def replay(monkeypatch, bars_after_signal, rules=SwingRules(max_gap_atr=5)):
    """One signal on day 5 with ATR 5, then the given (open, high, low, close) bars."""
    rows = [(100, 101, 99, 100)] * 6 + bars_after_signal
    o, h, l, c = (pd.DataFrame({"A": x}, index=DAYS[: len(rows)], dtype=float) for x in zip(*rows))
    p = make_panel({"A": c["A"].tolist()}, open=o, high=h, low=l, close=c)
    entry = c.notna() & False
    entry.iloc[5] = True
    fake = strategies.SwingSignals(entry, c * 0 + 1, c * 0 + 5, {})
    monkeypatch.setattr(backtest, "swing_signals", lambda *_: fake)
    return backtest.swing(p, rules)


def test_entry_is_next_open_and_target_fills(monkeypatch):
    r = replay(monkeypatch, [(102, 105, 101, 104), (105, 125, 104, 120)])
    t = r.trades.iloc[0]
    assert (t.entry, t.exit, t.reason) == (102, 122, "target")
    assert t.entry_date == DAYS[6]
    assert r.equity.iloc[-1] == pytest.approx(1_000_000 + t.pnl)


def test_stop_wins_when_both_levels_trade_in_one_bar(monkeypatch):
    t = replay(monkeypatch, [(100, 102, 99, 100), (100, 130, 80, 110)]).trades.iloc[0]
    assert (t.exit, t.reason) == (90, "stop")


def test_gap_through_the_stop_fills_at_the_open(monkeypatch):
    t = replay(monkeypatch, [(100, 102, 99, 100), (70, 75, 65, 72)]).trades.iloc[0]
    assert t.exit == 70


def test_gap_up_is_not_chased(monkeypatch):
    assert replay(monkeypatch, [(120, 121, 119, 120)] * 3, SwingRules(max_gap_atr=0.5)).trades.empty


def test_costs_are_charged_on_both_sides(monkeypatch):
    t = replay(monkeypatch, [(100, 101, 99, 100)] * 30).trades.iloc[0]
    assert t.reason == "time limit"
    assert t.return_pct == pytest.approx(-0.44, abs=0.01)


def test_long_term_keeps_holdings_until_they_leave_the_buffer():
    rules = LongTermRules(holdings=2, keep_within=3)
    scores = pd.Series({"A": 5, "B": 4, "C": 3, "D": 2})
    assert backtest.choose(scores, {"C", "D"}, rules, True) == ["C", "A"]
    assert backtest.choose(scores, {"C", "D"}, rules, False) == ["C"]


def test_long_term_owns_the_strongest_stock():
    n = len(DAYS)
    wobble = 1 + 0.01 * np.sin(np.arange(n))
    p = make_panel({"UP": np.linspace(100, 400, n) * wobble, "FLAT": np.linspace(100, 110, n) * wobble,
                    "DOWN": np.linspace(100, 50, n) * wobble})
    r = backtest.long_term(p, LongTermRules(holdings=1, keep_within=1))
    assert r.equity.iloc[-1] > 1_100_000
    assert r.trades.empty  # still holding UP


# Suggestions --------------------------------------------------------------------
def test_ideas_carry_levels_and_cautions(monkeypatch):
    p = random_panel()
    sig = strategies.swing_signals(p, SwingRules())
    sig.entry.iloc[-1] = [True] + [False] * 5
    monkeypatch.setattr(suggest, "swing_signals", lambda *_: sig)
    context = {"S0": {"news": ["negative"] * 3, "analyst_upside_pct": -4, "analyst_buy_pct": 20}}
    (idea,) = suggest.swing_ideas(p, SwingRules(), context, capital=100_000)
    assert idea["stop_loss"] < idea["close"] < idea["buy_up_to"] < idea["target"]
    assert idea["quantity"] * (idea["close"] - idea["stop_loss"]) <= 1_000
    assert len(idea["cautions"]) == 2


def test_journal_records_once_and_tracks_with_backtest_rules(tmp_path):
    p = make_panel({"A": [100.0] * 20 + [104.0] + [130.0] * 5})
    past = Panel(**{f: getattr(p, f).iloc[:20] for f in panel.FIELDS + ["member", "benchmark"]})
    path = tmp_path / "journal.csv"
    for _ in range(2):
        suggest.record(path, past, SwingRules(), [{"symbol": "A"}])
    journal = suggest.read_journal(path)
    assert len(journal) == 1
    assert suggest.track(journal, past, SwingRules())["status"][0] == "waiting for the next session"
    done = suggest.track(journal, p, SwingRules(max_gap_atr=3)).iloc[0]
    assert done.status == "target" and done.return_pct > 0


def test_long_term_ideas_are_strongest_first_and_score_is_explained():
    p = random_panel(n=8, seed=3)
    ideas = suggest.long_term_ideas(p, LongTermRules(), {}, 100_000)
    scores = [i["score"] for i in ideas]
    assert len(ideas) > 1 and scores == sorted(scores, reverse=True)
    assert [i["rank"] for i in ideas] == list(range(1, len(ideas) + 1))
    for i in ideas:
        assert i["momentum_pct"] / i["volatility_pct"] == pytest.approx(i["score"], abs=0.02)
