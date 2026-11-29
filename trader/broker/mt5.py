"""MetaTrader 5 bróker és adatforrás.

Követelmény: Windows, telepített és bejelentkezett MT5 terminál, `pip install MetaTrader5`.
A rendszer csak a saját (MAGIC számmal jelölt) pozícióihoz nyúl – a kézi kötéseidet békén hagyja.
"""
from __future__ import annotations

import logging
import math
import os
import time
from datetime import datetime, timezone

from ..data.base import DataFeed
from ..models import Account, Bar, Order, Position, Side
from .base import Broker

log = logging.getLogger(__name__)

_TF = {"1Min": "TIMEFRAME_M1", "5Min": "TIMEFRAME_M5", "15Min": "TIMEFRAME_M15",
       "30Min": "TIMEFRAME_M30", "1Hour": "TIMEFRAME_H1", "4Hour": "TIMEFRAME_H4", "1Day": "TIMEFRAME_D1"}
ACCOUNT_TRADE_MODE_REAL = 2


class MT5Error(RuntimeError):
    pass


def _import_mt5():
    try:
        import MetaTrader5 as mt5  # type: ignore
    except ImportError as e:
        raise MT5Error("Hiányzik a MetaTrader5 csomag (pip install MetaTrader5) – csak Windowson érhető el.") from e
    return mt5


class MT5Connection:
    """Közös kapcsolat a terminálhoz (bróker és adatforrás ugyanazt használja)."""

    def __init__(self, login: int | None = None, server: str | None = None, path: str | None = None,
                 password: str | None = None, mt5_module=None):
        self.mt5 = mt5_module or _import_mt5()
        kw = {}
        if path:
            kw["path"] = path
        if login:
            kw.update(login=int(login), server=server or "", password=password or os.environ.get("MT5_PASSWORD", ""))
        if not self.mt5.initialize(**kw):
            raise MT5Error(f"MT5 inicializálás sikertelen: {self.mt5.last_error()}")
        info = self.mt5.account_info()
        if info is None:
            raise MT5Error(f"Nincs bejelentkezett számla: {self.mt5.last_error()}")
        self.is_real = info.trade_mode == ACCOUNT_TRADE_MODE_REAL
        log.info("MT5 kapcsolódva: számla %s (%s), %s, %s", info.login, info.server,
                 "ÉLES" if self.is_real else "DEMÓ", info.currency)

    def ensure_symbol(self, symbol: str):
        info = self.mt5.symbol_info(symbol)
        if info is None:
            raise MT5Error(f"Ismeretlen szimbólum a brókernél: {symbol} (nézd meg a pontos nevet a Piacfigyelőben)")
        if not info.visible and not self.mt5.symbol_select(symbol, True):
            raise MT5Error(f"Nem sikerült a szimbólumot kiválasztani: {symbol}")
        return info


class MT5Broker(Broker):
    def __init__(self, conn: MT5Connection, magic: int = 260_001, deviation: int = 20, max_tick_age_s: int = 180):
        if conn.is_real and os.environ.get("TRADER_ALLOW_LIVE") != "yes":
            raise MT5Error("ÉLES MT5 számla! Éles kereskedéshez állítsd be: TRADER_ALLOW_LIVE=yes")
        self.conn, self.mt5 = conn, conn.mt5
        self.magic, self.deviation, self.max_tick_age = magic, deviation, max_tick_age_s
        self.symbols: list[str] = []
        self._ticks: dict[str, tuple[int | None, float]] = {}

    # ---- számla ----
    def _my_positions(self, symbol: str | None = None):
        res = self.mt5.positions_get(symbol=symbol) if symbol else self.mt5.positions_get()
        return [p for p in (res or ()) if p.magic == self.magic and p.type == self.mt5.POSITION_TYPE_BUY]

    def account(self) -> Account:
        info = self.mt5.account_info()
        if info is None:
            raise MT5Error(f"account_info hiba: {self.mt5.last_error()}")
        positions: dict[str, Position] = {}
        for p in self._my_positions():
            cur = positions.get(p.symbol)
            if cur:
                total = cur.qty + p.volume
                cur.avg_price = (cur.avg_price * cur.qty + p.price_open * p.volume) / total
                cur.qty = total
            else:
                positions[p.symbol] = Position(p.symbol, p.volume, p.price_open)
        # MT5-ben a "cash" megfelelője a szabad fedezet
        return Account(cash=float(info.margin_free), equity=float(info.equity), positions=positions)

    # ---- méretezés: összegből lot ----
    def size(self, symbol: str, notional: float, price: float) -> float:
        info = self.conn.ensure_symbol(symbol)
        contract = info.trade_contract_size or 1.0
        step = info.volume_step or info.volume_min or 1.0
        lots = math.floor(notional / (price * contract) / step + 1e-9) * step
        lots = min(lots, info.volume_max or lots)
        if lots < info.volume_min:
            return 0.0
        decimals = max(0, -int(math.floor(math.log10(step)))) if step < 1 else 0
        return round(lots, decimals)

    def _filling(self, info) -> int:
        fm = getattr(info, "filling_mode", 0)
        if fm & 1:
            return self.mt5.ORDER_FILLING_FOK
        if fm & 2:
            return self.mt5.ORDER_FILLING_IOC
        return self.mt5.ORDER_FILLING_RETURN

    def _send(self, request: dict) -> tuple[bool, object]:
        res = self.mt5.order_send(request)
        ok = res is not None and res.retcode == self.mt5.TRADE_RETCODE_DONE
        if not ok:
            log.error("order_send hiba: %s | %s", getattr(res, "retcode", None),
                      getattr(res, "comment", self.mt5.last_error()))
        return ok, res

    def submit(self, order: Order) -> Order:
        order.submitted_at = datetime.now(timezone.utc)
        info = self.conn.ensure_symbol(order.symbol)
        tick = self.mt5.symbol_info_tick(order.symbol)
        if tick is None:
            order.status = "rejected"
            return order
        base = {"action": self.mt5.TRADE_ACTION_DEAL, "symbol": order.symbol, "deviation": self.deviation,
                "magic": self.magic, "comment": (order.reason or "trader")[:31],
                "type_time": self.mt5.ORDER_TIME_GTC, "type_filling": self._filling(info)}
        if order.side is Side.BUY:
            ok, res = self._send({**base, "type": self.mt5.ORDER_TYPE_BUY, "volume": order.qty, "price": tick.ask})
            order.status = "filled" if ok else "rejected"
            if ok:
                order.id, order.fill_price = str(res.order), float(res.price or tick.ask)
            return order

        # eladás = a saját long pozíciók zárása jegyenként (hedging és netting számlán is működik)
        remaining, filled, ids = order.qty, 0.0, []
        for p in self._my_positions(order.symbol):
            if remaining <= 1e-9:
                break
            vol = min(p.volume, remaining)
            ok, res = self._send({**base, "type": self.mt5.ORDER_TYPE_SELL, "volume": vol,
                                  "price": tick.bid, "position": p.ticket})
            if ok:
                remaining -= vol
                filled += vol
                ids.append(str(res.order))
        order.status = "filled" if filled and remaining <= 1e-9 else ("partial" if filled else "rejected")
        order.id = ",".join(ids) or None
        order.fill_price = tick.bid if filled else None
        return order

    def is_market_open(self, now: datetime | None = None) -> bool:
        """Nyitott, ha a terminál kapcsolódik, és valamelyik figyelt szimbólum jegyzése
        az utóbbi `max_tick_age` másodpercben változott. (A tick ideje a bróker szerveridejében
        van, ezért nem az órához, hanem a változáshoz mérünk.)"""
        ti = self.mt5.terminal_info()
        if ti is None or not ti.connected:
            return False
        mono, open_ = time.monotonic(), False
        for s in self.symbols:
            info, tick = self.mt5.symbol_info(s), self.mt5.symbol_info_tick(s)
            if info is None or tick is None or info.trade_mode == self.mt5.SYMBOL_TRADE_MODE_DISABLED:
                continue
            if s not in self._ticks:  # első észlelés: még nem tudjuk, friss-e – a következő ciklus dönt
                self._ticks[s] = (tick.time, mono - self.max_tick_age)
                continue
            last_t, since = self._ticks[s]
            if tick.time != last_t:
                self._ticks[s] = (tick.time, mono)
                open_ = True
            elif mono - since < self.max_tick_age:
                open_ = True
        return open_

    def close(self) -> None:
        self.mt5.shutdown()


class MT5Feed(DataFeed):
    def __init__(self, conn: MT5Connection, timeframe: str = "1Min"):
        if timeframe not in _TF:
            raise ValueError(f"Nem támogatott timeframe MT5-höz: {timeframe} (elérhető: {sorted(_TF)})")
        self.conn, self.mt5 = conn, conn.mt5
        self.tf = getattr(self.mt5, _TF[timeframe])

    def latest_bars(self, symbols: list[str], limit: int) -> dict[str, list[Bar]]:
        out: dict[str, list[Bar]] = {}
        for sym in symbols:
            info = self.conn.ensure_symbol(sym)
            point = float(getattr(info, "point", 0.0) or 0.0)
            # 1-es pozíciótól: csak lezárt gyertyák (a 0. a még formálódó)
            rates = self.mt5.copy_rates_from_pos(sym, self.tf, 1, limit)
            if rates is None:
                log.warning("Nincs adat: %s (%s)", sym, self.mt5.last_error())
                out[sym] = []
                continue
            has_spread = "spread" in (rates.dtype.names or ())
            out[sym] = [Bar(sym, datetime.fromtimestamp(int(r["time"]), tz=timezone.utc), float(r["open"]),
                            float(r["high"]), float(r["low"]), float(r["close"]), float(r["tick_volume"]),
                            float(r["spread"]) * point if has_spread else 0.0)
                        for r in rates]
        return out

    def history(self, symbols: list[str], count: int, wait_s: float = 30.0, poll_s: float = 2.0) -> dict[str, list[Bar]]:
        """Backtesthez: a legutóbbi `count` lezárt gyertya szimbólumonként.

        Friss terminálindítás után az MT5 még tölti az előzményt, és régi/hiányos adatot ad.
        Ezért addig kérdezzük újra, amíg két egymást követő lekérés utolsó gyertyája egyezik
        (vagy lejár a `wait_s`)."""
        out: dict[str, list[Bar]] = {}
        for sym in symbols:
            self.conn.ensure_symbol(sym)
            deadline, prev, bars = time.monotonic() + wait_s, None, []
            while True:
                bars = self.latest_bars([sym], count)[sym]
                last = (bars[-1].time, len(bars)) if bars else None
                if last is not None and last == prev or time.monotonic() >= deadline:
                    break
                prev = last
                time.sleep(poll_s)
            if not bars:
                log.warning("Nincs előzményadat: %s", sym)
            out[sym] = bars
        return out


def save_csv(bars: list[Bar], path) -> None:
    """Gyertyák mentése a csv_feed által olvasható formátumban."""
    import csv
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["time", "open", "high", "low", "close", "volume", "spread"])
        for b in bars:
            w.writerow([b.time.isoformat(), b.open, b.high, b.low, b.close, b.volume, b.spread])


def symbol_specs(conn: MT5Connection, symbols: list[str]) -> dict[str, dict]:
    """A költségmodellhez szükséges szimbólumadatok (swap, pont, kontraktusméret)."""
    keys = ("point", "digits", "trade_contract_size", "volume_min", "volume_step", "swap_mode",
            "swap_long", "swap_short", "currency_base", "currency_profit", "spread")
    out = {}
    for s in symbols:
        info = conn.ensure_symbol(s)
        out[s] = {k: getattr(info, k) for k in keys if hasattr(info, k)}
    return out
