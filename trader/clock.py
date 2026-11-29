from __future__ import annotations

from datetime import datetime, time
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")


def us_market_open(now: datetime) -> bool:
    """Egyszerű NYSE nyitvatartás (H–P 9:30–16:00 New York-i idő). Ünnepnapokat nem ismer –
    valós brókernél a bróker saját órája (pl. Alpaca /v2/clock) a mérvadó."""
    ny = now.astimezone(NY)
    return ny.weekday() < 5 and time(9, 30) <= ny.time() < time(16, 0)
