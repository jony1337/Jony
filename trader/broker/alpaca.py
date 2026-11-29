"""Alpaca (https://alpaca.markets) bróker és adatforrás – amerikai részvények, ingyenes paper számla."""
from __future__ import annotations

import logging
import os
import uuid
from datetime import datetime, timedelta, timezone

import requests

from ..data.base import DataFeed
from ..models import Account, Bar, Order, Position
from .base import Broker

log = logging.getLogger(__name__)

PAPER_URL = "https://paper-api.alpaca.markets"
LIVE_URL = "https://api.alpaca.markets"
DATA_URL = "https://data.alpaca.markets"

_TF_MINUTES = {"1Min": 1, "5Min": 5, "15Min": 15, "30Min": 30, "1Hour": 60, "1Day": 1440}


class AlpacaError(RuntimeError):
    pass


class _Client:
    def __init__(self, key: str | None, secret: str | None, timeout: float = 15.0):
        if not key or not secret:
            raise AlpacaError("Hiányzik az APCA_API_KEY_ID / APCA_API_SECRET_KEY környezeti változó.")
        self.s = requests.Session()
        self.s.headers.update({"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret})
        self.timeout = timeout

    def request(self, method: str, url: str, **kw):
        r = self.s.request(method, url, timeout=self.timeout, **kw)
        if r.status_code >= 400:
            raise AlpacaError(f"{method} {url} -> {r.status_code}: {r.text[:300]}")
        return r.json() if r.content else None


class AlpacaBroker(Broker):
    def __init__(self, key: str | None, secret: str | None, live: bool = False):
        if live and os.environ.get("TRADER_ALLOW_LIVE") != "yes":
            raise AlpacaError("Éles kereskedéshez állítsd be: TRADER_ALLOW_LIVE=yes (szándékos megerősítés).")
        self.base = LIVE_URL if live else PAPER_URL
        self.c = _Client(key, secret)

    def account(self) -> Account:
        a = self.c.request("GET", f"{self.base}/v2/account")
        pos = self.c.request("GET", f"{self.base}/v2/positions") or []
        positions = {p["symbol"]: Position(p["symbol"], float(p["qty"]), float(p["avg_entry_price"])) for p in pos}
        return Account(cash=float(a["cash"]), equity=float(a["equity"]), positions=positions)

    def submit(self, order: Order) -> Order:
        body = {
            "symbol": order.symbol,
            "qty": str(order.qty),
            "side": order.side.value,
            "type": "market",
            "time_in_force": "day",
            "client_order_id": f"trader-{uuid.uuid4().hex[:20]}",
        }
        try:
            res = self.c.request("POST", f"{self.base}/v2/orders", json=body)
            order.id, order.status = res["id"], res["status"]
            if res.get("filled_avg_price"):
                order.fill_price = float(res["filled_avg_price"])
        except AlpacaError as e:
            log.error("Megbízás elutasítva: %s", e)
            order.status = "rejected"
        order.submitted_at = datetime.now(timezone.utc)
        return order

    def is_market_open(self, now: datetime | None = None) -> bool:
        return bool(self.c.request("GET", f"{self.base}/v2/clock")["is_open"])


class AlpacaFeed(DataFeed):
    def __init__(self, key: str | None, secret: str | None, timeframe: str = "1Min", feed: str = "iex"):
        if timeframe not in _TF_MINUTES:
            raise ValueError(f"Nem támogatott timeframe: {timeframe}")
        self.c = _Client(key, secret)
        self.timeframe, self.feed = timeframe, feed

    def latest_bars(self, symbols: list[str], limit: int) -> dict[str, list[Bar]]:
        # elég hosszú visszatekintés, hogy hétvégén / zárva tartáskor is legyen `limit` gyertya
        span = max(timedelta(days=7), timedelta(minutes=_TF_MINUTES[self.timeframe] * limit * 5))
        start = (datetime.now(timezone.utc) - span).isoformat().replace("+00:00", "Z")
        out: dict[str, list[Bar]] = {}
        for sym in symbols:
            res = self.c.request("GET", f"{DATA_URL}/v2/stocks/{sym}/bars", params={
                "timeframe": self.timeframe, "start": start, "limit": limit,
                "sort": "desc", "feed": self.feed, "adjustment": "split"})
            raw = (res or {}).get("bars") or []
            out[sym] = [Bar(sym, datetime.fromisoformat(b["t"].replace("Z", "+00:00")),
                            b["o"], b["h"], b["l"], b["c"], b.get("v", 0)) for b in reversed(raw)]
        return out
