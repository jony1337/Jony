from __future__ import annotations

import itertools
from datetime import datetime, timezone

from ..models import Account, Order, Position, Side
from .base import Broker


class SimBroker(Broker):
    """Memóriában futó papírkereskedés: azonnali teljesülés az utolsó áron + csúszás + jutalék."""

    def __init__(self, cash: float = 100_000.0, commission: float = 0.0, slippage_bps: float = 0.0,
                 always_open: bool = True):
        self.cash = cash
        self.commission = commission
        self.slippage = slippage_bps / 10_000
        self.always_open = always_open
        self.positions: dict[str, Position] = {}
        self.prices: dict[str, float] = {}
        self.fills: list[Order] = []
        self._ids = itertools.count(1)

    def update_prices(self, prices: dict[str, float]) -> None:
        self.prices.update(prices)

    def account(self) -> Account:
        mv = sum(p.qty * self.prices.get(s, p.avg_price) for s, p in self.positions.items())
        positions = {s: Position(p.symbol, p.qty, p.avg_price) for s, p in self.positions.items()}
        return Account(cash=self.cash, equity=self.cash + mv, positions=positions)

    def submit(self, order: Order) -> Order:
        price = self.prices.get(order.symbol)
        order.id = f"sim-{next(self._ids)}"
        order.submitted_at = datetime.now(timezone.utc)
        if price is None or order.qty <= 0:
            order.status = "rejected"
            return order
        fill = price * (1 + self.slippage) if order.side is Side.BUY else price * (1 - self.slippage)
        pos = self.positions.get(order.symbol)
        if order.side is Side.BUY:
            cost = fill * order.qty + self.commission
            if cost > self.cash + 1e-9:
                order.status = "rejected"
                return order
            self.cash -= cost
            if pos:
                total = pos.qty + order.qty
                pos.avg_price = (pos.avg_price * pos.qty + fill * order.qty) / total
                pos.qty = total
            else:
                self.positions[order.symbol] = Position(order.symbol, order.qty, fill)
        else:
            if not pos or pos.qty < order.qty - 1e-9:
                order.status = "rejected"  # long-only: nincs short
                return order
            self.cash += fill * order.qty - self.commission
            pos.qty -= order.qty
            if pos.qty <= 1e-9:
                del self.positions[order.symbol]
        order.status, order.fill_price = "filled", fill
        self.fills.append(order)
        return order

    def is_market_open(self, now: datetime | None = None) -> bool:
        if self.always_open:
            return True
        from ..clock import us_market_open
        return us_market_open(now or datetime.now(timezone.utc))
