from __future__ import annotations

from ..indicators import rsi, sma
from ..models import Bar, Target
from .base import Strategy


class RsiReversion(Strategy):
    """Átlaghoz visszatérés: vesz, ha túladott (RSI < oversold) és a hosszú trend felfelé mutat;
    elad, ha túlvett (RSI > exit)."""

    name = "rsi_reversion"

    def __init__(self, period: int = 14, oversold: float = 30, exit: float = 55, trend: int = 100):
        self.period, self.oversold, self.exit, self.trend = period, oversold, exit, trend

    @property
    def warmup(self) -> int:
        return max(self.period + 1, self.trend)

    def target(self, bars: list[Bar], in_position: bool) -> Target:
        closes = [b.close for b in bars]
        r, t = rsi(closes, self.period), sma(closes, self.trend)
        if r is None or t is None:
            return Target.HOLD
        if in_position:
            return Target.FLAT if r > self.exit else Target.HOLD
        return Target.LONG if r < self.oversold and closes[-1] > t else Target.HOLD
