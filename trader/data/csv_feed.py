from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path

from ..models import Bar
from .base import DataFeed


def _parse_time(value: str) -> datetime:
    value = value.strip().replace("Z", "+00:00")
    dt = datetime.fromisoformat(value)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def load_csv(path: str | Path, symbol: str | None = None) -> list[Bar]:
    """CSV betöltése. Elvárt oszlopok (kis/nagybetű mindegy): time|date|timestamp, open, high, low, close[, volume]."""
    path = Path(path)
    symbol = symbol or path.stem.upper()
    bars = []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            r = {k.strip().lower(): v for k, v in row.items() if k}
            t = r.get("time") or r.get("date") or r.get("timestamp") or r.get("datetime")
            if not t:
                raise ValueError(f"{path}: hiányzik az idő oszlop")
            bars.append(Bar(symbol, _parse_time(t), float(r["open"]), float(r["high"]),
                            float(r["low"]), float(r["close"]), float(r.get("volume") or 0),
                            float(r.get("spread") or 0)))
    bars.sort(key=lambda b: b.time)
    return bars


class CSVFeed(DataFeed):
    def __init__(self, data: dict[str, list[Bar]]):
        self.data = data

    def latest_bars(self, symbols: list[str], limit: int) -> dict[str, list[Bar]]:
        return {s: self.data[s][-limit:] for s in symbols if s in self.data}
