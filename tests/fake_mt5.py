"""A MetaTrader5 Python csomag minimális utánzata teszteléshez (Linuxon nincs valódi)."""
from types import SimpleNamespace as NS

import numpy as np


class FakeMT5:
    TIMEFRAME_M1, TIMEFRAME_M5, TIMEFRAME_M15, TIMEFRAME_M30 = 1, 5, 15, 30
    TIMEFRAME_H1, TIMEFRAME_H4, TIMEFRAME_D1 = 16385, 16388, 16408
    POSITION_TYPE_BUY, POSITION_TYPE_SELL = 0, 1
    ORDER_TYPE_BUY, ORDER_TYPE_SELL = 0, 1
    TRADE_ACTION_DEAL, ORDER_TIME_GTC = 1, 0
    ORDER_FILLING_FOK, ORDER_FILLING_IOC, ORDER_FILLING_RETURN = 0, 1, 2
    TRADE_RETCODE_DONE = 10009
    SYMBOL_TRADE_MODE_DISABLED = 0

    def __init__(self, real=False):
        self.real = real
        self.price = {"EURUSD": 1.1000, "US500": 5000.0}
        self.specs = {"EURUSD": dict(trade_contract_size=100_000, volume_min=0.01, volume_step=0.01, volume_max=100),
                      "US500": dict(trade_contract_size=1, volume_min=0.1, volume_step=0.1, volume_max=50)}
        self.positions, self.requests, self._ticket, self.tick_time = [], [], 1000, 1_700_000_000
        self.equity = 10_000.0

    def initialize(self, **kw): self.init_kw = kw; return True
    def shutdown(self): self.closed = True
    def last_error(self): return (0, "ok")
    def terminal_info(self): return NS(connected=True)
    def account_info(self):
        return NS(login=1, server="Demo", currency="USD", trade_mode=2 if self.real else 0,
                  equity=self.equity, margin_free=self.equity * 0.9)

    def symbol_info(self, s):
        if s not in self.specs: return None
        return NS(visible=True, filling_mode=2, trade_mode=4, **self.specs[s])

    def symbol_select(self, s, v): return True
    def symbol_info_tick(self, s): return NS(bid=self.price[s] - 0.0001, ask=self.price[s] + 0.0001, time=self.tick_time)

    def positions_get(self, symbol=None):
        return tuple(p for p in self.positions if symbol is None or p.symbol == symbol)

    def order_send(self, r):
        self.requests.append(r)
        self._ticket += 1
        if r["type"] == self.ORDER_TYPE_BUY:
            self.positions.append(NS(ticket=self._ticket, symbol=r["symbol"], type=0, volume=r["volume"],
                                     price_open=r["price"], magic=r["magic"]))
        else:
            p = next(p for p in self.positions if p.ticket == r["position"])
            p.volume = round(p.volume - r["volume"], 8)
            if p.volume <= 0: self.positions.remove(p)
        return NS(retcode=self.TRADE_RETCODE_DONE, order=self._ticket, price=r["price"], comment="done")

    def copy_rates_from_pos(self, s, tf, start, count):
        dt = np.dtype([("time", "i8"), ("open", "f8"), ("high", "f8"), ("low", "f8"), ("close", "f8"), ("tick_volume", "i8")])
        base = self.price[s]
        return np.array([(1_700_000_000 + 60 * i, base, base, base, base * (1 + i * 1e-4), 10) for i in range(count)], dtype=dt)
