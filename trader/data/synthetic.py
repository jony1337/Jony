from __future__ import annotations

import math
import random
from datetime import datetime, timedelta, timezone

from ..models import Bar
from .base import DataFeed


def generate_bars(symbol: str, n: int, start_price: float = 100.0, drift: float = 0.0002,
                  vol: float = 0.01, seed: int | None = None,
                  start: datetime | None = None, step: timedelta = timedelta(minutes=1)) -> list[Bar]:
    """Geometriai Brown-mozgással generált árfolyam – teszteléshez, offline demóhoz."""
    rng = random.Random(seed)
    t = start or datetime(2026, 1, 2, 14, 30, tzinfo=timezone.utc)
    price = start_price
    bars = []
    for _ in range(n):
        o = price
        c = o * math.exp(drift - vol * vol / 2 + vol * rng.gauss(0, 1))
        h = max(o, c) * (1 + abs(rng.gauss(0, vol / 3)))
        l = min(o, c) * (1 - abs(rng.gauss(0, vol / 3)))
        bars.append(Bar(symbol, t, o, h, l, c, rng.randint(1_000, 50_000)))
        price, t = c, t + step
    return bars


class SyntheticFeed(DataFeed):
    """Minden lekérdezéskor egy új gyertyát „termel” – hálózat nélküli élő szimulációhoz."""

    def __init__(self, symbols: list[str], history: int = 300, seed: int = 42):
        self._rng = random.Random(seed)
        self._bars: dict[str, list[Bar]] = {
            s: generate_bars(s, history, start_price=self._rng.uniform(50, 400), seed=self._rng.randint(0, 10**9))
            for s in symbols
        }

    def _tick(self, symbol: str) -> None:
        last = self._bars[symbol][-1]
        nxt = generate_bars(symbol, 2, start_price=last.close, seed=self._rng.randint(0, 10**9),
                            start=last.time + timedelta(minutes=1))[0]
        self._bars[symbol].append(nxt)

    def latest_bars(self, symbols: list[str], limit: int) -> dict[str, list[Bar]]:
        out = {}
        for s in symbols:
            if s not in self._bars:
                self._bars[s] = generate_bars(s, limit, seed=self._rng.randint(0, 10**9))
            self._tick(s)
            out[s] = self._bars[s][-limit:]
        return out
