from __future__ import annotations

from abc import ABC, abstractmethod

from ..models import Bar


class DataFeed(ABC):
    @abstractmethod
    def latest_bars(self, symbols: list[str], limit: int) -> dict[str, list[Bar]]:
        """A legutóbbi `limit` darab lezárt gyertya szimbólumonként, időrendben."""
