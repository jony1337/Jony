from __future__ import annotations

import logging
import signal
import time
from datetime import datetime, timezone
from pathlib import Path

from .broker.base import Broker
from .clock import NY
from .data.base import DataFeed
from .journal import Journal
from .models import Bar, Order, Side, Target
from .risk import RiskManager
from .strategies.base import Strategy

log = logging.getLogger(__name__)


class Engine:
    """Egy kereskedési ciklus (`step`) – ugyanez fut élőben és backtestben."""

    def __init__(self, broker: Broker, strategy: Strategy, risk: RiskManager, journal: Journal | None = None):
        self.broker, self.strategy, self.risk, self.journal = broker, strategy, risk, journal
        # kényszerített kiszállás után addig nem lépünk vissza, amíg a stratégia egyszer FLAT-et nem mond
        self.reentry_blocked: set[str] = set()

    def step(self, bars: dict[str, list[Bar]], now: datetime,
             fill_prices: dict[str, float] | None = None) -> list[Order]:
        """`fill_prices`: backtestben a következő gyertya nyitóára, hogy ne legyen „jövőbelátás”."""
        bars = {s: b for s, b in bars.items() if b}
        self.broker.update_prices({s: b[-1].close for s, b in bars.items()})
        account = self.broker.account()
        self.risk.new_cycle(now.astimezone(NY).date(), account)

        sells: list[tuple[str, Target, str]] = []
        buys: list[tuple[str, Target, str]] = []
        for sym, series in bars.items():
            price = series[-1].close
            in_pos = sym in account.positions
            forced = self.risk.forced_exit(sym, account, price)
            if forced:
                self.reentry_blocked.add(sym)
                sells.append((sym, Target.FLAT, forced))
                continue
            if len(series) < self.strategy.warmup:
                continue
            tgt = self.strategy.target(series, in_pos)
            if tgt is Target.FLAT:
                self.reentry_blocked.discard(sym)
                if in_pos:
                    sells.append((sym, tgt, f"{self.strategy.name}: flat"))
            elif tgt is Target.LONG and not in_pos and sym not in self.reentry_blocked:
                buys.append((sym, tgt, f"{self.strategy.name}: long"))

        prices = {s: b[-1].close for s, b in bars.items()}
        if fill_prices:
            prices.update(fill_prices)
            self.broker.update_prices(fill_prices)
        executed: list[Order] = []
        for sym, tgt, reason in sells + buys:  # előbb eladás, hogy legyen készpénz
            account = self.broker.account()
            order = self.risk.plan_order(sym, tgt, account, prices[sym], reason, sizer=self.broker.size)
            if not order:
                continue
            order = self.broker.submit(order)
            executed.append(order)
            log.info("%s %s %g @ %s [%s] – %s", order.side.value.upper(), sym, order.qty,
                     f"{order.fill_price:.2f}" if order.fill_price else "piaci", order.status, reason)
            if self.journal:
                self.journal.order(order)
        return executed


class LiveRunner:
    """Végtelen ciklus: adat → jelzés → kockázat → megbízás, amíg le nem állítják."""

    def __init__(self, engine: Engine, feed: DataFeed, symbols: list[str], lookback: int,
                 poll_seconds: int, kill_switch_file: str, journal: Journal | None = None,
                 max_consecutive_errors: int = 10):
        self.engine, self.feed, self.symbols = engine, feed, symbols
        self.lookback, self.poll = lookback, poll_seconds
        self.kill_switch = Path(kill_switch_file)
        self.journal = journal
        self.max_errors = max_consecutive_errors
        self._stop = False

    def stop(self, *_):
        log.info("Leállítási kérés érkezett, a ciklus végén kilépek.")
        self._stop = True

    def _sleep(self, seconds: float):
        end = time.monotonic() + seconds
        while not self._stop and time.monotonic() < end:
            time.sleep(min(1.0, end - time.monotonic()))

    def run(self, max_cycles: int | None = None) -> None:
        signal.signal(signal.SIGINT, self.stop)
        signal.signal(signal.SIGTERM, self.stop)
        errors = cycles = 0
        log.info("Indulás: %s, stratégia=%s, %ds ciklus", self.symbols, self.engine.strategy.name, self.poll)
        while not self._stop:
            if self.kill_switch.exists():
                log.warning("Vészleállító fájl (%s) észlelve – leállás.", self.kill_switch)
                break
            try:
                if self.engine.broker.is_market_open():
                    bars = self.feed.latest_bars(self.symbols, self.lookback)
                    self.engine.step(bars, datetime.now(timezone.utc))
                    acct = self.engine.broker.account()
                    if self.journal:
                        self.journal.equity(acct)
                    log.info("Tőke %.2f | készpénz %.2f | pozíciók: %s%s", acct.equity, acct.cash,
                             {s: p.qty for s, p in acct.positions.items()} or "-",
                             f" | LEÁLLÍTVA: {self.engine.risk.state.halted_reason}" if self.engine.risk.halted else "")
                else:
                    log.info("A piac zárva, várakozás…")
                errors = 0
            except Exception as e:  # a ciklusnak túl kell élnie egy-egy hálózati hibát
                errors += 1
                log.exception("Hiba a ciklusban (%d/%d): %s", errors, self.max_errors, e)
                if self.journal:
                    self.journal.event("error", repr(e))
                if errors >= self.max_errors:
                    log.critical("Túl sok egymást követő hiba – leállás.")
                    break
                self._sleep(min(self.poll * errors, 600))
                continue
            cycles += 1
            if max_cycles and cycles >= max_cycles:
                break
            self._sleep(self.poll)
        log.info("Leállt.")
