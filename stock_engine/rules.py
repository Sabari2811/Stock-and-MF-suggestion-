"""The categories in use. Change them here and both backtests and suggestions follow.

Pullback and momentum were chosen on 2023-24 data. The dry-up, breakout and support rules were
written down once and not tuned. All have now been checked on 2025-26, so any further tuning
needs fresh data to test on.
"""
from stock_engine.strategies import LongTermRules, SwingRules


def _swing(setup: str) -> SwingRules:
    return SwingRules(setup=setup, stop_atr=2.0, target_r=None, trail_atr=3.0, max_days=60)


SWING = {name: _swing(name) for name in ("dry-up", "breakout", "support", "pullback")}
MOMENTUM = LongTermRules(lookbacks=(252,), holdings=15, keep_within=30, market_filter=True)
UNDERVALUED = LongTermRules(holdings=15, keep_within=30)
