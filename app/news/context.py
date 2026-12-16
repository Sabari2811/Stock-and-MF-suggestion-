"""Google News RSS headlines with stock-level relevance and a simple tone score.

News is supporting evidence only. Its weight in the composite is 5% and it can
never turn a setup into a trade on its own.
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import quote

import feedparser
import requests

NEWS_TIMEOUT = 8

POSITIVE = [
    r"\bbeats?\b", r"profit (rises|jumps|surges|up)", r"\border (win|wins|inflow)\b", r"\bupgrade[sd]?\b",
    r"\bbuyback\b", r"\bapproval\b", r"\brecord (high|profit|revenue)\b", r"strong demand", r"\bloss narrows\b",
    r"\brate cut\b", r"\bbags?\b.*\border\b", r"\bsurges?\b", r"\brall(y|ies)\b",
]
NEGATIVE = [
    r"\bmiss(es)?\b", r"\bdowngrade[sd]?\b", r"\bfraud\b", r"\bpenalt(y|ies)\b", r"\bprobe\b", r"\braid\b",
    r"\bloss widens\b", r"\bnet loss\b", r"\bdefault(s|ed)?\b", r"\bwarning\b", r"weak demand", r"\bplunges?\b",
    r"\bslumps?\b", r"\bcrash(es)?\b", r"\bresigns?\b", r"profit (falls|drops|declines)", r"\bsebi (order|ban)\b",
]


def _fetch(url: str) -> list:
    try:
        resp = requests.get(url, timeout=NEWS_TIMEOUT, headers={"User-Agent": "stock-intelligence/1.0"})
        resp.raise_for_status()
    except requests.RequestException:
        return []
    return feedparser.parse(resp.content).entries


def google_news(query: str, limit: int = 10, max_age_days: int = 7) -> list[dict]:
    url = "https://news.google.com/rss/search?q=" + quote(query) + "&hl=en-IN&gl=IN&ceid=IN:en"
    cutoff = datetime.now(timezone.utc) - timedelta(days=max_age_days)
    out, seen = [], set()
    for e in _fetch(url):
        title = e.get("title", "")
        key = re.sub(r"\W+", " ", title.rsplit(" - ", 1)[0].lower()).strip()
        if not key or key in seen:
            continue
        seen.add(key)
        published = e.get("published", "")
        try:
            dt = parsedate_to_datetime(published).astimezone(timezone.utc)
        except Exception:
            dt = None
        if dt is None or dt < cutoff:
            continue  # undated headlines are treated as stale
        out.append({"title": title, "link": e.get("link", ""), "published": dt, "summary": e.get("summary", "")})
        if len(out) >= limit:
            break
    return sorted(out, key=lambda n: n["published"], reverse=True)


def classify_headline(title: str) -> str:
    t = title.lower()
    pos = sum(bool(re.search(p, t)) for p in POSITIVE)
    neg = sum(bool(re.search(p, t)) for p in NEGATIVE)
    if pos > neg:
        return "POSITIVE"
    if neg > pos:
        return "NEGATIVE"
    return "NEUTRAL"


def _relevant(title: str, symbol: str, name: str | None) -> bool:
    t = title.lower()
    if re.search(rf"\b{re.escape(symbol.lower())}\b", t):
        return True
    if name:
        core = re.sub(r"\b(ltd|limited|india|industries|corporation|company|co)\b\.?", "", name.lower()).strip()
        words = [w for w in core.split() if len(w) > 2][:2]
        return bool(words) and all(w in t for w in words)
    return False


def stock_news(symbol: str, name: str | None = None, limit: int = 6, max_age_days: int = 5) -> dict:
    """Recent, relevant, de-duplicated headlines for one company plus a tone score (-30..30)."""
    query = f'"{name}"' if name else f"{symbol} share"
    items = [n for n in google_news(f"{query} stock", limit * 2, max_age_days) if _relevant(n["title"], symbol, name)]
    items = items[:limit]
    for n in items:
        n["impact"] = classify_headline(n["title"])
    tone = sum(15 if n["impact"] == "POSITIVE" else -15 if n["impact"] == "NEGATIVE" else 0 for n in items)
    return {"items": items, "score": max(-30, min(30, tone)) if items else None}
