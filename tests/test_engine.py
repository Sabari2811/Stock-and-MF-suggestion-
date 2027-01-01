import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from stock_engine import analyst, backtest, base_patterns, chart_patterns, deals, intraday, panel, price_action, rules, store, strategies, suggest, universe
from stock_engine.nse_mcp import NseClient, NseError
from stock_engine.panel import Panel
from stock_engine.strategies import LongTermRules, SwingRules

DAYS = pd.bdate_range("2023-01-02", periods=420)


def make_panel(closes: dict, benchmark=None, **overrides) -> Panel:
    c = pd.DataFrame(closes, index=DAYS[: len(next(iter(closes.values())))]).astype(float)
    f = dict(open=c.copy(), high=c * 1.01, low=c * 0.99, close=c, volume=c * 0 + 1e6, value=c * 0 + 1e9,
             member=c.notna(), sound=c.notna())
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
            if tool == "cm_get_equity_stocks":
                return {"stocks": [{"symbol": "NEW", "series": "EQ", "value": 20.0}, {"symbol": "TINY", "series": "EQ", "value": 1.0}] if a["symbolFilter"] == "N" else []}
            if tool == "get_top_by_volume":
                return {"date": a["date"], "stocks": [{"symbol": "A", "traded_value": 1, "series": "EQ"}]}
            if tool == "get_corporate_actions":
                return {"actions": []}
            return {"data": [dict(date=a["endDate"], series="EQ", open=1, high=1, low=1, close=1, prevClose=1, volume=1, totalTradedValue=1)]}
    s, fake = store.Store(":memory:"), Fake()
    assert set(store.update(s, fake, date(2024, 1, 1), date(2024, 12, 31), log=lambda m: None)) >= {"A", "NEW"}
    assert "TINY" not in set(s.bars()["symbol"])
    history = lambda: sum(tool != "cm_get_equity_stocks" for tool, _ in fake.calls)  # that list is always read
    full = history()
    fake.calls.clear()
    store.update(s, fake, date(2024, 1, 1), date(2024, 12, 31), log=lambda m: None)
    assert history() < full / 5
    fake.call = lambda *a, **k: {"error": "backend down"}
    with pytest.raises(NseError):
        store._history(fake, "A", date(2024, 1, 1), date(2024, 1, 5))


def test_a_liquid_stock_is_still_updated_after_one_quiet_day():
    s = store.Store(":memory:")
    for symbol, value in (("LIQUID", 30e7), ("SMALL", 5e7)):
        s.save_bars(symbol, [dict(date=f"2024-12-{d:02}", series="EQ", open=1, high=1, low=1, close=1, prevClose=1, volume=1,
                                  totalTradedValue=value if d < 30 else 1e7) for d in range(2, 31)], "2024-12-02", "2024-12-30")
    assert store.usually_active(s, date(2024, 12, 31)) == ["LIQUID"]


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


def test_large_deals_spot_a_transfer_within_one_group():
    clients = pd.Series({"VALIANT MASTER FUND": 87.7, "VALIANT MAURITIUS": -87.7, "ACME FUND": 20.0, "ACME LTD": -90.0})
    assert deals.is_transfer(clients[["VALIANT MASTER FUND"]], clients)
    assert not deals.is_transfer(clients[["ACME FUND"]], clients)
    assert not deals.is_transfer(clients[["VALIANT MASTER FUND", "ACME FUND"]], clients)


def test_large_deals_net_out_traders_and_replace_a_reread_day():
    head = "Date,Symbol,Security Name,Client Name,Buy/Sell,Quantity Traded,Trade Price / Wght. Avg. Price,Remarks\n"
    rows = deals.parse(head + "\n".join([
        "23-DEC-2026,AAA,Aaa Ltd,BIG  FUND,BUY,2000000,100.00,-", "23-DEC-2026,AAA,Aaa Ltd,OWNER,SELL,\"2,000,000\",100.00,-",
        "23-DEC-2026,BBB,Bbb Ltd,TRADER,BUY,5000000,100.00,-", "23-DEC-2026,BBB,Bbb Ltd,TRADER,SELL,4900000,100.00,-"]))
    s = store.Store(":memory:")
    s.save_deals("bulk", rows)
    s.save_deals("bulk", rows)
    assert len(s.deals()) == 4
    (d,) = deals.big_buyers(s.deals(), pd.DatetimeIndex(["2026-12-23", "2026-12-24"]))
    assert (d["symbol"], d["bought_crore"], d["buyers"][0]["client"], d["sellers"][0]["client"]) == ("AAA", 20, "BIG FUND", "OWNER")
    assert deals.big_buyers(s.deals(), pd.bdate_range("2026-12-24", periods=6)) == []  # too old
    assert deals.parse(head + "NO RECORDS,,,,,,,") == []
    with pytest.raises(ValueError):
        deals.parse("<html></html>")


# Strategies -------------------------------------------------------------------
def random_panel(n=6, seed=1):
    rng = np.random.default_rng(seed)
    closes = {f"S{i}": 100 * np.exp(np.cumsum(rng.normal(0.001, 0.02, len(DAYS)))) for i in range(n)}
    p = make_panel(closes)
    p.volume = pd.DataFrame(rng.uniform(5e5, 3e6, p.close.shape), index=p.close.index, columns=p.close.columns)
    return p


@pytest.mark.parametrize("setup", ["breakout", "pullback", "support", "price-action", "chart-patterns", "base-patterns"])
def test_signals_do_not_change_when_the_future_is_removed(setup):
    p = random_panel(60 if setup == "base-patterns" else 6)  # bases are rare
    cut = 330
    short = Panel(**{f: getattr(p, f).iloc[:cut] for f in panel.FIELDS + ["member", "benchmark", "sound"]})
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
    fake = strategies.SwingSignals(entry, c * 0 + 1, c * 0 + 5, {}, c * 0 + rules.stop_atr * 5)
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
def test_ideas_carry_levels_and_limit_the_risk(monkeypatch):
    p = random_panel()
    sig = strategies.swing_signals(p, SwingRules())
    sig.entry.iloc[-1] = [True] + [False] * 5
    monkeypatch.setattr(suggest, "swing_signals", lambda *_: sig)
    rules = SwingRules(trail_atr=3)
    (idea,) = suggest.swing_ideas(p, rules, 100_000)
    assert idea["stop_loss"] < idea["close"] < idea["buy_up_to"]
    assert idea["quantity"] * (idea["close"] - idea["stop_loss"]) <= 1_000
    found = suggest.swing_ideas(p, rules, 100_000, only={"S3": {"time": "10:15"}, "S4": {"time": "11:00"}})
    assert {i["symbol"]: i["time"] for i in found} == {"S3": "10:15", "S4": "11:00"}
    assert found[0]["score"] >= found[1]["score"]
    sig.entry.iloc[-1] = [True, True] + [False] * 4
    sig.rank.iloc[-1, 1] = np.nan  # listed too recently for a 60-day return
    assert [i["symbol"] for i in suggest.swing_ideas(p, rules, 100_000)] == ["S0"]


def test_journal_records_once_and_tracks_with_backtest_rules(tmp_path):
    p = make_panel({"A": [100.0] * 20 + [104.0] + [130.0] * 5})
    past = Panel(**{f: getattr(p, f).iloc[:20] for f in panel.FIELDS + ["member", "benchmark", "sound"]})
    path = tmp_path / "journal.csv"
    for _ in range(2):
        suggest.record(path, past, "breakout", [{"symbol": "A", "close": 104.0, "stop_loss": 100.0}])
    journal = suggest.read_journal(path)
    assert len(journal) == 1
    assert suggest.track(journal, past, {}, SwingRules())["status"][0] == "waiting for the next session"
    done = suggest.track(journal, p, {"breakout": SwingRules(max_gap_atr=50)}, SwingRules(max_gap_atr=0)).iloc[0]
    assert done.status == "target" and done.return_pct > 0


def test_momentum_ideas_are_strongest_first_and_score_is_explained():
    ideas = suggest.momentum_ideas(random_panel(n=8, seed=3), LongTermRules(), 100_000)
    scores = [i["score"] for i in ideas]
    assert len(ideas) > 1 and scores == sorted(scores, reverse=True)
    for i in ideas:
        assert i["momentum_pct"] / i["volatility_pct"] == pytest.approx(i["score"], abs=0.02)


def test_bar_names_three_and_puts_the_soundest_first():
    n = len(DAYS)
    wobble = 1 + 0.01 * np.sin(np.arange(n))
    p = make_panel({s: np.linspace(100, end, n) * wobble for s, end in zip("ABCDE", (500, 400, 300, 200, 900))})
    p.tested = p.member.copy()
    p.tested["E"] = False  # the strongest, but not a stock the backtest could have held
    out = suggest.bar(p, rules.BAR, 100_000)
    assert [i["symbol"] for i in out["picks"]] == ["A", "B", "C"] and out["keep"] == list("ABCD")
    reviews = {"A": {"passed": 3, "of": 6}, "B": {"passed": 5, "of": 6}, "C": {"passed": 2, "of": 2}}
    assert [i["symbol"] for i in suggest.first_choice(out["picks"], reviews)] == ["B", "A", "C"]
    p.benchmark = pd.Series(np.linspace(130, 100, n), index=p.close.index)
    assert suggest.bar(p, rules.BAR, 100_000)["picks"] == []


def test_top_picks_prefer_more_checks_passed_then_more_categories():
    lists = {"breakout": [{"symbol": s} for s in "ABC"], "momentum": [{"symbol": s} for s in "BD"]}
    reviews = {"A": dict(passed=5, of=5), "B": dict(passed=5, of=5), "C": dict(passed=3, of=6), "D": dict(passed=2, of=2)}
    reviews = {s: r | {"newly_listed": False, "demerged_on": None} for s, r in reviews.items()}
    picks = suggest.top_picks(lists, reviews)
    assert [i["symbol"] for i in picks] == ["B", "A", "C"]  # D has too few answers to judge
    assert picks[0]["categories"] == ["breakout", "momentum"]


def one_stock(closes, volume=None):
    """Candles that open at the previous close, with an ATR of 2 throughout."""
    c = np.array(closes, float)
    o = np.r_[c[0], c[:-1]]
    v = np.full(len(c), 100.0) if volume is None else np.array(volume, float)
    return o, np.maximum(o, c) + 0.1, np.minimum(o, c) - 0.1, c, v, np.full(len(c), 2.0)


def patterns_on(closes, at, **kw):
    bits, level, stop, _ = price_action.find(*one_stock(closes, **kw), price_action.DAILY)
    return price_action.names(bits[at]), level[at], stop[at]


def leg(*turns, steps=8):
    """Straight price legs between turning points."""
    return [turns[0]] + [x for a, b in zip(turns, turns[1:]) for x in np.linspace(a, b, steps + 1)[1:]]


def loud(n, *days):
    return [300 if i in days else 100 for i in range(n)]


def test_breakout_needs_two_touches_and_volume_then_retest():
    path = leg(90, 100, 92, 100, 92, 100, 95) + [97, 99, 102, 101.5, 101, 100.3, 100.2, 103]
    day = path.index(102)
    names, level, stop = patterns_on(path, day, volume=loud(len(path), day))
    assert "Resistance breakout" in names and level == pytest.approx(100.1) and stop == pytest.approx(98.1)
    assert patterns_on(path, day)[0] == []  # no volume, no breakout
    assert patterns_on(path, -1, volume=loud(len(path), day))[0] == ["Breakout and retest"]
    once = leg(90, 80, 100, 95, 85) + [92, 99, 102]
    assert "Resistance breakout" not in patterns_on(once, -1, volume=loud(len(once), len(once) - 1))[0]


def test_support_bounce_needs_a_level_that_never_broke():
    held = leg(110, 100, 110, 100, 108, 100.3) + [102, 103]
    assert "Support bounce" in patterns_on(held, -2)[0]
    broke = leg(110, 100, 110, 97, 108, 100.3) + [102, 103]
    assert "Support bounce" not in patterns_on(broke, -2)[0]


def test_reversal_patterns_break_their_neckline():
    double = leg(130, 100, 110, 100, 108) + [109, 112]
    assert "Double bottom" in patterns_on(double, -1, volume=loud(len(double), len(double) - 1))[0]
    shoulders = leg(130, 105, 112, 98, 112, 105, 111) + [111.5, 114]
    assert "Inverse head and shoulders" in patterns_on(shoulders, -1, volume=loud(len(shoulders), len(shoulders) - 1))[0]


def shape_on(path, heavy=True, shape=chart_patterns.DAILY, judge=chart_patterns.judge):
    """The pattern on the last candle of a path whose ATR is 2."""
    f = pd.DataFrame(dict(zip(["open", "high", "low", "close"], one_stock(path))))
    flat = f["close"] * 0
    return chart_patterns.latest(f, flat + 2, flat + (3 if heavy else 1), shape, judge)


ASCENDING = leg(92, 110, 100, 110, 103, 110, 106, steps=6) + [107, 108]
SYMMETRICAL = leg(92, 114, 94, 111, 97, 108, 101, steps=6)


def test_triangles_form_then_break_out_on_volume():
    forming = shape_on(ASCENDING)
    assert (forming.name, forming.status) == ("Ascending triangle", "forming")
    assert forming.level == pytest.approx(110.1) and forming.stop == pytest.approx(108.1)
    assert shape_on(ASCENDING + [112]).status == "breakout"
    assert shape_on(ASCENDING + [112], heavy=False) is None
    assert shape_on(SYMMETRICAL).name == "Symmetrical triangle"
    assert shape_on(leg(92, 110, 90, 110, 88, 110, 86, 100, steps=6)) is None  # lines that spread apart


def test_flag_needs_a_sharp_rise_and_a_shallow_rest():
    base = [100, 100.5] * 15
    rest = [118, 117.5, 117, 116.5, 116, 115.5]
    pole = [104, 108, 112, 116, 120]
    assert (shape_on(base + pole + rest).name, shape_on(base + pole + rest).status) == ("Bull flag", "forming")
    assert shape_on(base + pole + rest + [120]).status == "breakout"
    assert shape_on(base + pole + [116, 112, 108, 104, 103, 103]) is None
    assert shape_on(base + [101, 102, 103, 104, 105] + [104.5, 104, 103.8, 103.5, 103.2]) is None


def bowl(rim, depth, n):
    """A round dip: the closes of a parabola from rim to rim."""
    return [rim - depth * (1 - (2 * k / n - 1) ** 2) for k in range(1, n + 1)]


def base_on(path, heavy=True):
    return shape_on(path, heavy, base_patterns.DAILY, base_patterns.judge)


CUP = leg(90, 120, steps=20) + bowl(120, 24, 60)
HANDLE = [118, 116, 115, 114, 116, 117]


def test_cup_needs_a_round_bowl_a_prior_rise_and_a_shallow_handle():
    forming = base_on(CUP + HANDLE)
    assert (forming.name, forming.status) == ("Cup and handle", "forming")
    assert forming.level == pytest.approx(120.1) and forming.stop == pytest.approx(118.1)
    assert base_on(CUP + HANDLE + [122]).status == "breakout"
    assert base_on(CUP + HANDLE + [122], heavy=False) is None
    pointed = leg(90, 120, 96, 120, steps=30) + HANDLE
    assert base_on(pointed) is None or base_on(pointed).name != "Cup and handle"
    deep = CUP + [116, 111, 107, 104, 108, 112, 116]
    assert base_on(deep) is None or base_on(deep).name != "Cup and handle"


def test_saucer_is_a_bowl_without_a_handle():
    path = leg(110, 120, steps=20) + bowl(120, 24, 60)[:-2]
    assert (base_on(path).name, base_on(path).status) == ("Saucer", "forming")


def test_bases_after_a_fall_break_their_neckline():
    double = leg(130, 100, 110, 100, 108, steps=12)
    assert (base_on(double).name, base_on(double).status) == ("Double bottom", "forming")
    assert base_on(double + [112]).status == "breakout"
    triple = leg(130, 100, 110, 100, 110, 100, 108, steps=12)
    assert base_on(triple).name == "Triple bottom"
    shoulders = leg(130, 105, 112, 98, 112, 105, 111, steps=12)
    assert base_on(shoulders).name == "Inverse head and shoulders"
    assert base_on(leg(130, 100, 110, 92, 100, steps=12)) is None  # a lower low is not a base


def test_falling_wedge_is_not_a_triangle():
    path = leg(120, 126, 108, 117, 104, 110, 101, steps=8) + [102, 103]
    assert base_on(path).name == "Falling wedge"
    assert shape_on(path) is None


def test_shape_ideas_plan_a_forming_pattern_from_its_line():
    n = 200
    path = [90 + 0.01 * i for i in range(n)] + ASCENDING
    p = make_panel({"A": path})
    (idea,) = suggest.shape_ideas(p, SwingRules("chart-patterns", target_r=3), 100_000, {})
    shape = idea["shapes"][0]
    assert (shape["timeframe"], shape["status"]) == ("daily", "forming")
    assert idea["stop_loss"] < idea["close"] < idea["entry"] == shape["level"] < idea["target"]


def test_weekly_candle_waits_for_the_end_of_the_week():
    p = random_panel(1)
    cut = next(i for i in range(200, 210) if DAYS[i].day_name() == "Wednesday")
    short = Panel(**{f: getattr(p, f).iloc[: cut + 1] for f in panel.FIELDS + ["member", "benchmark", "sound"]})
    weeks = price_action.weekly_candles(short, p.close.columns)
    assert weeks["close"].index[-1] == DAYS[cut - 3]
    assert weeks["high"].iloc[-1, 0] == p.high.iloc[cut - 7: cut - 2, 0].max()


def candles(last_day, volume=300):
    """Five flat sessions with a high of 101, then the given closes at 9:15, 9:30, ..."""
    rows = []
    for d, day in enumerate(pd.bdate_range("2026-12-14", periods=6)):
        for k in range(3):
            close = last_day[k] if d == 5 else 100
            rows.append((day + pd.Timedelta(minutes=555 + 15 * k), max(close, 100) + 1, close, volume if d == 5 else 100))
    return pd.DataFrame(rows, columns=["at", "high", "close", "volume"]).set_index("at")


def test_15_minute_breakout_needs_volume_and_must_hold():
    assert intraday.breakout(candles([100, 103, 104])) == {"level": 101.0, "time": "09:30", "volume_ratio": 3.0}
    assert intraday.breakout(candles([100, 103, 104], volume=150)) is None
    assert intraday.breakout(candles([100, 103, 100])) is None  # fell back below the level
    assert intraday.breakout(candles([100, 100, 100])) is None


def test_volume_dry_up_needs_spike_then_quiet_then_tight_range():
    n = 300
    c = pd.Series(np.linspace(100, 160, n) + np.sin(np.arange(n)))
    v = pd.Series(1e6, index=range(n))
    c.iloc[-8:] = [170, 170.3, 170.1, 170.4, 170.2, 170.3, 170.1, 170.2]
    v.iloc[-8], v.iloc[-3:] = 4e6, 4e5

    def fires(closes, volumes):
        p = make_panel({"A": closes.tolist()})
        p.volume = pd.DataFrame({"A": volumes.to_numpy()}, index=p.close.index)
        return bool(strategies.swing_signals(p, SwingRules(setup="dry-up")).entry.iloc[-1, 0])

    assert fires(c, v)
    no_spike, busy, loose = v.copy(), v.copy(), c.copy()
    no_spike.iloc[-8], busy.iloc[-3:], loose.iloc[-2] = 1e6, 1e6, 185
    assert not fires(c, no_spike)
    assert not fires(c, busy)
    assert not fires(loose, v)


# Company accounts -------------------------------------------------------------
def accounts_table(**fields):
    ends = pd.to_datetime(["2022-03-31", "2023-03-31"])
    return pd.DataFrame([{"symbol": "A", "field": f, "date": d, "value": float(x)}
                         for f, xs in fields.items() for d, x in zip(ends, xs)])


def test_accounts_are_only_known_after_the_reporting_deadline():
    close = pd.DataFrame({"A": 10.0}, index=pd.date_range("2023-03-01", "2023-06-30"))
    facts = panel.company_facts(accounts_table(profit=[100, 120], equity=[500, 600], shares=[100, 100], debt=[0, 60]), close)
    assert facts["latest_profit"].loc["2023-06-13", "A"] == 100
    assert facts["latest_profit"].loc["2023-06-14", "A"] == 120
    assert facts["pe"].iloc[-1, 0] == pytest.approx(1000 / 120)
    assert facts["debt_to_equity"].iloc[-1, 0] == pytest.approx(0.1)


def test_accounts_from_before_the_listing_cannot_value_a_company():
    close = pd.DataFrame({"A": 10.0}, index=pd.date_range("2023-06-01", "2023-06-30"))  # listed after March
    facts = panel.company_facts(accounts_table(profit=[100, 120], equity=[500, 600], shares=[100, 100]), close)
    assert facts["pe"].isna().all().all() and facts["roe"].isna().all().all()
    assert facts["latest_profit"].iloc[-1, 0] == 120


def test_ratios_are_blank_for_a_year_after_a_demerger():
    days = pd.to_datetime(["2023-05-31", "2023-06-01", "2024-08-13", "2024-08-15"])
    facts = {k: pd.DataFrame({"A": 1.0}, index=days) for k in ("pe", "roe", "market_cap")}
    panel.forget_demerged(facts, action("A", "2023-06-01", "Demerger"))
    assert facts["pe"]["A"].notna().tolist() == [True, False, False, True]
    assert facts["market_cap"]["A"].notna().all()


def test_review_counts_only_checks_with_data():
    p = make_panel({"A": np.linspace(50, 100, 300)})
    values = dict(pe=20.0, lender=False, latest_profit=12.0, previous_profit=10.0, earnings=12.0, roe=0.2,
                  debt_to_equity=np.nan, cash_flow=-1.0, price_to_book=4.0, market_cap=5e9)
    p.facts = {k: p.close.notna() & v if isinstance(v, bool) else p.close * 0 + v for k, v in values.items()}
    quarters = pd.DataFrame({"symbol": "A", "field": "profit_quarter", "date": pd.to_datetime(["2023-03-31", "2024-03-31"]), "value": [4.0, 5.0]})
    r = analyst.review(p, "A", {True: 10, False: 40}, quarters, action("A", p.close.index[-5], "Bonus 1:1").assign(type="BONUS"))
    assert (r["passed"], r["of"]) == (5, 6)  # debt is unknown, cash flow fails
    assert r["quarter_profit_growth_pct"] == 25 and r["market_cap_crore"] == 500
    assert r["split_or_bonus"][0].startswith("Bonus 1:1")


def test_one_off_profit_does_not_make_a_stock_cheap():
    close = pd.DataFrame({"A": 10.0}, index=pd.date_range("2023-03-20", "2023-06-30"))
    facts = panel.company_facts(accounts_table(profit=[100, 1000], equity=[500, 600], shares=[100, 100]), close)
    assert facts["earnings"].iloc[-1, 0] == 150


def test_value_list_drops_weak_and_expensive_companies():
    p = make_panel({s: [100.0] * 80 for s in ["GOOD", "DEAR", "DEBT", "SHRINK", "LOSS"]})
    row = lambda *x: p.close * 0 + np.array(x, dtype=float)
    p.facts = {
        "earnings": row(10, 10, 10, 10, -5), "latest_profit": row(10, 10, 10, 10, -5), "previous_profit": row(8, 8, 8, 12, 8),
        "roe": row(.25, .3, .2, .2, -.1), "debt_to_equity": row(.1, .1, 3, .1, .1), "cash_flow": row(5, 5, 5, 5, 5),
        "pe": row(8, 60, 9, 20, np.nan), "lender": row(0, 0, 0, 0, 0).astype(bool),
    }
    last = strategies.value_scores(p).iloc[-1]
    assert last.dropna().index.tolist() == ["GOOD"]


def test_dollar_accounts_are_converted_but_share_counts_are_not():
    from stock_engine import fundamentals
    usd = pd.Series([80.0], index=pd.to_datetime(["2022-01-01"]))
    point = lambda n, x: {"meta": {"type": [n]}, n: [{"asOfDate": "2023-03-31", "currencyCode": "USD", "reportedValue": {"raw": x}}]}
    reply = {"timeseries": {"result": [point("annualTotalDebt", 2), point("annualOrdinarySharesNumber", 7), {"meta": {"type": ["annualCurrentAssets"]}}]}}
    assert [r[3] for r in fundamentals.parse("INFY", reply, usd)] == [160, 7]
