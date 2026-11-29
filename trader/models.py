from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum


@dataclass(frozen=True)
class Bar:
    """Egy gyertya (OHLCV)."""

    symbol: str
    time: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0
    spread: float = 0.0   # bid-ask különbség árban (MT5 adatból), 0 ha ismeretlen


class Side(str, Enum):
    BUY = "buy"
    SELL = "sell"


class Target(str, Enum):
    """A stratégia által kért célállapot egy szimbólumra (long-only)."""

    LONG = "long"
    FLAT = "flat"
    HOLD = "hold"  # nincs vélemény: maradjon, ami van


@dataclass
class Position:
    symbol: str
    qty: float
    avg_price: float

    @property
    def cost_basis(self) -> float:
        return self.qty * self.avg_price


@dataclass
class Order:
    symbol: str
    side: Side
    qty: float
    reason: str = ""
    id: str | None = None
    status: str = "new"
    fill_price: float | None = None
    submitted_at: datetime | None = None


@dataclass
class Account:
    cash: float
    equity: float
    positions: dict[str, Position] = field(default_factory=dict)
