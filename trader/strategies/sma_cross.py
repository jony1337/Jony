from __future__ import annotations

from ..indicators import sma
from ..models import Bar, Target
from .base import Strategy


class SmaCross(Strategy):
    """Trendkövető: long, ha a gyors mozgóátlag a lassú fölött van, egyébként kiszáll."""

    name = "sma_cross"

    def __init__(self, fast: int = 20, slow: int = 50):
        if fast >= slow:
            raise ValueError("fast < slow kell legyen")
        self.fast, self.slow = fast, slow

    @property
    def warmup(self) -> int:
        return self.slow

    def target(self, bars: list[Bar], in_position: bool) -> Target:
        closes = [b.close for b in bars]
        f, s = sma(closes, self.fast), sma(closes, self.slow)
        if f is None or s is None:
            return Target.HOLD
        return Target.LONG if f > s else Target.FLAT
