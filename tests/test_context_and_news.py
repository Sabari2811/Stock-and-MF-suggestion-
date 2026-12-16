import pandas as pd

from app.core.models import MarketRegime
from app.market.context import build_context, market_regime, sector_strength
from app.news.context import _relevant, classify_headline


def snap(nifty, vix=14.0):
    return pd.DataFrame([{"name": "NIFTY 50", "price": 25000, "change_pct": nifty, "source": "t"},
                         {"name": "INDIA VIX", "price": vix, "change_pct": 0.0, "source": "t"}])


def test_regimes():
    assert build_context(snap(0.8)).regime == MarketRegime.BULLISH
    assert build_context(snap(-0.8)).regime == MarketRegime.BEARISH
    assert build_context(snap(0.1)).regime == MarketRegime.NEUTRAL
    assert build_context(snap(0.8, vix=24)).regime == MarketRegime.HIGH_RISK
    assert build_context(snap(-2.0)).regime == MarketRegime.HIGH_RISK
    assert build_context(snap(0.8, vix=19)).regime == MarketRegime.NEUTRAL  # rising but nervous


def test_unknown_when_nifty_missing():
    ctx = build_context(pd.DataFrame())
    assert ctx.source == "unknown"
    assert market_regime(pd.DataFrame()) == "UNKNOWN"


def test_sector_strength_breadth_and_min_members():
    rows = [{"sector": "Banks", "change_pct": c} for c in (1, 1.5, 2, 0.5, -0.2)]
    rows += [{"sector": "IT", "change_pct": c} for c in (-1, -2, -1.5, -0.5, 0.1)]
    rows += [{"sector": "Tiny", "change_pct": 5}]
    out = sector_strength(pd.DataFrame(rows)).set_index("sector")
    assert "Tiny" not in out.index
    assert out.loc["Banks", "score"] > 55 > 45 > out.loc["IT", "score"]


def test_headline_classification_avoids_substring_traps():
    assert classify_headline("RBI rate cut lifts banks") == "POSITIVE"
    assert classify_headline("Company Q2 loss narrows, revenue up") == "POSITIVE"
    assert classify_headline("Infosys shares plunge after guidance cut warning") == "NEGATIVE"
    assert classify_headline("Board meeting scheduled") == "NEUTRAL"


def test_news_relevance():
    assert _relevant("Reliance Industries Q3 profit rises", "RELIANCE", "Reliance Industries Ltd")
    assert _relevant("HIIL bags order", "HIIL", "Hindusthan Insulators & Industries Ltd")
    assert not _relevant("Sensex falls 500 points", "RELIANCE", "Reliance Industries Ltd")


def test_load_dotenv_reads_file_without_overriding(tmp_path, monkeypatch):
    from app.config import load_dotenv

    env = tmp_path / ".env"
    env.write_text('# comment\nFOO_TOKEN="abc"\nEXISTING=new\nEMPTY=\n')
    monkeypatch.delenv("FOO_TOKEN", raising=False)
    monkeypatch.setenv("EXISTING", "old")
    load_dotenv(env)
    import os

    assert os.environ["FOO_TOKEN"] == "abc"
    assert os.environ["EXISTING"] == "old"
    assert "EMPTY" not in os.environ
    monkeypatch.delenv("FOO_TOKEN")
