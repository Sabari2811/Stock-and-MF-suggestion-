"""The categories in use. Change them here and both backtests and suggestions follow.

Pullback and momentum were chosen on 2023-24 data. The dry-up, breakout and support rules were
written down once and not tuned. All have now been checked on 2025-26, so any further tuning
needs fresh data to test on. Price action was added in December 2026.
"""
from dataclasses import replace

from stock_engine.strategies import LongTermRules, SwingRules


def _swing(setup: str) -> SwingRules:
    return SwingRules(setup=setup, stop_atr=2.0, target_r=None, trail_atr=3.0, max_days=60)


SWING = {name: _swing(name) for name in ("dry-up", "breakout", "support", "pullback")}
# Its stop sits under the pattern's own level. Of four exits tried on 2023-24, a target of three
# times the risk without a trailing stop did best. Listing stocks with both a daily and a weekly
# pattern first did worse than listing by strength alone.
SWING["price-action"] = SwingRules(setup="price-action", target_r=3.0, trail_atr=None, max_days=60)
# Triangles, flags, cups and other bases reuse those exits; nothing was tuned for them.
for _name in ("chart-patterns", "base-patterns"):
    SWING[_name] = replace(SWING["price-action"], setup=_name)
MOMENTUM = LongTermRules(lookbacks=(252,), holdings=15, keep_within=30, market_filter=True)
# The suggestions bar: the three strongest momentum stocks. Requiring sound accounts as well was tried
# and lost money in 2025-26, so accounts only decide which of the three comes first.
BAR = replace(MOMENTUM, holdings=3, keep_within=6)
UNDERVALUED = LongTermRules(holdings=15, keep_within=30)
