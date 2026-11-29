from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date

from .config import RiskConfig
from .models import Account, Order, Side, Target

log = logging.getLogger(__name__)


@dataclass
class RiskState:
    day: date | None = None
    day_start_equity: float = 0.0
    orders_today: int = 0
    halted_reason: str | None = None
    order_limit_warned: bool = False
    peak: dict[str, float] = field(default_factory=dict)


class RiskManager:
    """Minden megbízás itt megy át. A stratégia csak kér – a kockázatkezelő dönt."""

    def __init__(self, cfg: RiskConfig):
        self.cfg = cfg
        self.state = RiskState()

    # ---- napi állapot ----
    def new_cycle(self, today: date, account: Account) -> None:
        if self.state.day != today:
            self.state = RiskState(day=today, day_start_equity=account.equity)
            log.info("Új kereskedési nap: %s, nyitó tőke %.2f", today, account.equity)
        if self.state.day_start_equity > 0:
            loss = 1 - account.equity / self.state.day_start_equity
            if loss >= self.cfg.max_daily_loss_pct and not self.state.halted_reason:
                self.state.halted_reason = f"napi veszteséglimit elérve ({loss:.2%})"
                log.warning("LEÁLLÍTÁS: %s", self.state.halted_reason)

    @property
    def halted(self) -> bool:
        return self.state.halted_reason is not None

    # ---- kényszerített kiszállás ----
    def forced_exit(self, symbol: str, account: Account, price: float) -> str | None:
        pos = account.positions.get(symbol)
        if not pos or pos.qty <= 0:
            return None
        change = price / pos.avg_price - 1
        if change <= -self.cfg.stop_loss_pct:
            return f"stop-loss ({change:.2%})"
        if change >= self.cfg.take_profit_pct:
            return f"take-profit ({change:.2%})"
        return None

    # ---- célállapotból megbízás ----
    def plan_order(self, symbol: str, target: Target, account: Account, price: float,
                   reason: str = "", sizer: Callable[[str, float, float], float] | None = None) -> Order | None:
        if price <= 0 or not math.isfinite(price):
            return None
        pos = account.positions.get(symbol)
        held = pos.qty if pos else 0.0

        if target is Target.FLAT and held > 0:
            # kiszállást a napi limit után is engedünk – a kockázatcsökkentés mindig mehet
            return self._count(Order(symbol, Side.SELL, held, reason or "flat"))

        if target is not Target.LONG or held > 0:
            return None
        if self.halted:
            return None
        if self.state.orders_today >= self.cfg.max_orders_per_day:
            if not self.state.order_limit_warned:
                log.warning("Napi megbízáslimit (%d) elérve – ma már nincs új vétel", self.cfg.max_orders_per_day)
                self.state.order_limit_warned = True
            return None
        if len([p for p in account.positions.values() if p.qty > 0]) >= self.cfg.max_open_positions:
            return None

        reserve = account.equity * self.cfg.min_cash_reserve_pct
        budget = min(account.equity * self.cfg.max_position_pct, account.cash - reserve)
        if budget <= 0:
            return None
        qty = sizer(symbol, budget, price) if sizer else math.floor(budget / price)
        if qty <= 0:
            return None
        return self._count(Order(symbol, Side.BUY, qty, reason or "long"))

    def _count(self, order: Order) -> Order:
        self.state.orders_today += 1
        return order
