from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

from .models import Account, Order

SCHEMA = """
CREATE TABLE IF NOT EXISTS orders (
    ts TEXT, id TEXT, symbol TEXT, side TEXT, qty REAL, status TEXT, fill_price REAL, reason TEXT
);
CREATE TABLE IF NOT EXISTS equity (ts TEXT, cash REAL, equity REAL, positions INTEGER);
CREATE TABLE IF NOT EXISTS events (ts TEXT, level TEXT, message TEXT);
"""


class Journal:
    """Minden megbízás, tőkeállapot és esemény SQLite-ba kerül – utólag visszakereshető."""

    def __init__(self, path: str):
        self.db = sqlite3.connect(path)
        self.db.executescript(SCHEMA)

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def order(self, o: Order) -> None:
        self.db.execute("INSERT INTO orders VALUES (?,?,?,?,?,?,?,?)",
                        (self._now(), o.id, o.symbol, o.side.value, o.qty, o.status, o.fill_price, o.reason))
        self.db.commit()

    def equity(self, a: Account) -> None:
        self.db.execute("INSERT INTO equity VALUES (?,?,?,?)", (self._now(), a.cash, a.equity, len(a.positions)))
        self.db.commit()

    def event(self, level: str, message: str) -> None:
        self.db.execute("INSERT INTO events VALUES (?,?,?)", (self._now(), level, message))
        self.db.commit()

    def close(self) -> None:
        self.db.close()
