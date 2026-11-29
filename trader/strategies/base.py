from __future__ import annotations

from abc import ABC, abstractmethod

from ..models import Bar, Target


class Strategy(ABC):
    name: str = "base"

    @property
    @abstractmethod
    def warmup(self) -> int:
        """Ennyi gyertya kell, mielőtt jelzést ad."""

    @abstractmethod
    def target(self, bars: list[Bar], in_position: bool) -> Target:
        """Célállapot a gyertyák alapján (a legutolsó a legfrissebb)."""
