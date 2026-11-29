from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any


@dataclass
class RiskConfig:
    max_position_pct: float = 0.10      # egy pozíció max. a tőke hány %-a
    max_open_positions: int = 5         # egyszerre max. hány pozíció
    max_daily_loss_pct: float = 0.03    # napi veszteség, ami után leáll a kereskedés
    stop_loss_pct: float = 0.05         # pozíciónkénti stop-loss
    take_profit_pct: float = 0.15       # pozíciónkénti profitrealizálás
    min_cash_reserve_pct: float = 0.05  # ennyi készpénz mindig maradjon
    max_orders_per_day: int = 50        # elszabadult ciklus elleni védelem


@dataclass
class StrategyConfig:
    name: str = "sma_cross"
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class MT5Config:
    login: int | None = None           # üresen: a terminálban már bejelentkezett számlát használja
    server: str | None = None
    path: str | None = None            # terminal64.exe útvonala, ha nem az alapértelmezett
    magic: int = 260001                # ezzel jelöli a saját kötéseit
    deviation: int = 20                # max. csúszás pontban


@dataclass
class Config:
    mode: str = "sim"                  # sim | alpaca-paper | alpaca-live | mt5
    symbols: list[str] = field(default_factory=lambda: ["AAPL", "MSFT", "SPY"])
    timeframe: str = "1Min"
    lookback_bars: int = 200
    poll_seconds: int = 60
    starting_cash: float = 100_000.0   # csak sim módban
    commission: float = 0.0            # megbízásonként, sim módban
    slippage_bps: float = 2.0          # sim módban
    db_path: str = "trader.db"
    kill_switch_file: str = "STOP"
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    mt5: MT5Config = field(default_factory=MT5Config)

    # titkok csak környezeti változóból jönnek, sosem fájlból
    @property
    def alpaca_key(self) -> str | None:
        return os.environ.get("APCA_API_KEY_ID")

    @property
    def alpaca_secret(self) -> str | None:
        return os.environ.get("APCA_API_SECRET_KEY")


def _build(cls, data: dict[str, Any]):
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"Ismeretlen beállítás(ok) a(z) {cls.__name__} alatt: {sorted(unknown)}")
    return cls(**data)


def load_config(path: str | Path | None = None) -> Config:
    data: dict[str, Any] = {}
    if path:
        with open(path, "rb") as fh:
            data = tomllib.load(fh)
    risk = _build(RiskConfig, data.pop("risk", {}))
    strategy = _build(StrategyConfig, data.pop("strategy", {}))
    mt5 = _build(MT5Config, data.pop("mt5", {}))
    cfg = _build(Config, data)
    cfg.risk, cfg.strategy, cfg.mt5 = risk, strategy, mt5
    if env_mode := os.environ.get("TRADER_MODE"):
        cfg.mode = env_mode
    if cfg.mode not in {"sim", "alpaca-paper", "alpaca-live", "mt5"}:
        raise ValueError(f"Érvénytelen mode: {cfg.mode}")
    return cfg
