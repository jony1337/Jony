from __future__ import annotations

import math
from abc import ABC, abstractmethod
from datetime import datetime

from ..models import Account, Order


class Broker(ABC):
    @abstractmethod
    def account(self) -> Account: ...

    @abstractmethod
    def submit(self, order: Order) -> Order: ...

    @abstractmethod
    def is_market_open(self, now: datetime | None = None) -> bool: ...

    def update_prices(self, prices: dict[str, float]) -> None:
        """Szimulált brókerek ebből számolnak; valós brókernél nincs teendő."""

    def size(self, symbol: str, notional: float, price: float) -> float:
        """Adott összegből megbízási mennyiség. Alapból egész darab részvény; MT5-nél lot."""
        return float(math.floor(notional / price)) if price > 0 else 0.0

    def close(self) -> None:
        """Kapcsolat lezárása kilépéskor."""
