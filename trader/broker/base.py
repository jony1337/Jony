from __future__ import annotations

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
