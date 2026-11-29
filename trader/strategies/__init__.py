from __future__ import annotations

from .base import Strategy
from .rsi_reversion import RsiReversion
from .sma_cross import SmaCross

REGISTRY: dict[str, type[Strategy]] = {SmaCross.name: SmaCross, RsiReversion.name: RsiReversion}


def build_strategy(name: str, params: dict | None = None) -> Strategy:
    try:
        cls = REGISTRY[name]
    except KeyError:
        raise ValueError(f"Ismeretlen stratégia: {name}. Elérhető: {sorted(REGISTRY)}") from None
    return cls(**(params or {}))


__all__ = ["Strategy", "SmaCross", "RsiReversion", "REGISTRY", "build_strategy"]
