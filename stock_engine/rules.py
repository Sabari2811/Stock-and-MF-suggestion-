"""The rules in use. Change them here and both backtests and suggestions follow.

Chosen on 2023-24 data only, from four swing and three long-term variants, then checked
once on 2025-26. If you tune them again, 2025-26 is no longer an unseen test.
"""
from stock_engine.strategies import LongTermRules, SwingRules

SWING = SwingRules(setup="pullback", stop_atr=2.0, target_r=None, trail_atr=3.0, max_days=60)
LONG_TERM = LongTermRules(lookbacks=(252,), holdings=15, keep_within=30, market_filter=True)
