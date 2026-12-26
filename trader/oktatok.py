"""Ismert gyors kereskedők és oktatók nyilvánosan elmondott szabályai, valódi bid/ask árakon mérve.

    python -m trader.oktatok adat\\tick        # a trader.hullam által mentett 5 másodperces adaton; oktatok.txt, oktatok.json

Minden szabályt úgy kódoltunk, ahogy a forrás leírja; ahol a forrás hiányos, a kiegészítés a SZABALYOK leírásában áll.
Minden szabály tükrözve, eladásra is fut. Döntés a gyertya zárásakor, kötés a következő 5 másodperces gyertya nyitóján,
vétel az ask, eladás a bid áron. A paramétereket nem hangoljuk.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from .hullam import COMMISSION_BP, day_t, exit_trade, group, load

H = 3600
OPEN, CLOSE = 9 * H + 1800, 16 * H        # New York-i részvénypiac nyitása és zárása


def ny_time(t: np.ndarray, utc: bool) -> np.ndarray:
    """New York-i helyi idő másodpercben. Az MT5-szerver ideje New York + 7 óra; a nyilvános adat UTC."""
    if not utc:
        return t - 7 * H
    from datetime import datetime, timezone
    z, hours = ZoneInfo("America/New_York"), t // H
    u, inv = np.unique(hours, return_inverse=True)
    off = np.array([int(datetime.fromtimestamp(int(x) * H, timezone.utc).astimezone(z).utcoffset().total_seconds()) for x in u])
    return t + off[inv]


@dataclass
class Candles:
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray
    a: np.ndarray          # az első és az utolsó 5 másodperces gyertya indexe
    z: np.ndarray
    ny: np.ndarray         # kezdés New York-i idő szerint
    day: np.ndarray
    sec: np.ndarray        # a nap másodperce


def candles(d: dict, ny: np.ndarray, minutes: int) -> Candles:
    k = ny // (60 * minutes)
    a = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
    z = np.r_[a[1:], len(k)] - 1
    mo, mc = (d["bo"] + d["ao"]) / 2, (d["bc"] + d["ac"]) / 2
    mh, ml = (d["bh"] + d["ah"]) / 2, (d["bl"] + d["al"]) / 2
    start = k[a] * 60 * minutes
    return Candles(mo[a], np.maximum.reduceat(mh, a), np.minimum.reduceat(ml, a), mc[z], a, z, start,
                   start // 86400, start % 86400)


def ema(x, n):
    out, k, e = np.empty(len(x)), 2 / (n + 1), x[0]
    for i, v in enumerate(x.tolist()):
        e += k * (v - e)
        out[i] = e
    return out


def atr(b: Candles, n=14):
    pc = np.r_[b.o[0], b.c[:-1]]
    tr = np.maximum(b.h, pc) - np.minimum(b.l, pc)
    c = np.r_[0.0, np.cumsum(tr)]
    out = np.full(len(tr), np.nan)
    out[n - 1:] = (c[n:] - c[:-n]) / n
    return out


class Market:
    def __init__(self, d: dict, utc: bool):
        self.d, self.t, self.ny = d, d["t"], ny_time(d["t"], utc)
        self.mid = (d["bc"] + d["ac"]) / 2
        self.cache: dict = {}
        self.out: list = []

    def bars(self, m) -> Candles:
        if m not in self.cache:
            self.cache[m] = candles(self.d, self.ny, m)
        return self.cache[m]

    def sessions(self, m, start, end):
        """Naponként a [start, end) közé eső gyertyák indexei, hétköznap."""
        b = self.bars(m)
        for day in np.unique(b.day):
            if (day + 3) % 7 >= 5:
                continue
            i, j = np.searchsorted(b.ny, (day * 86400 + start, day * 86400 + end))
            if j > i:
                yield int(day), np.arange(i, j)

    def cross(self, i0, i1, s, level, stop=None):
        """Az első 5 másodperces gyertya, amely átlépi a szintet (a stop szintje előtt)."""
        seg = s * self.mid[i0:i1]
        up = np.flatnonzero(seg > s * level)
        if not len(up):
            return None
        if stop is not None:
            dn = np.flatnonzero(seg[:up[0]] < s * stop)
            if len(dn):
                return None
        return i0 + int(up[0])

    def trade(self, name, after, s, stop, R=None, target=None, limit=2 * H, until=None):
        """Belépés az `after` indexű 5 másodperces gyertya utáni nyitón."""
        d, i = self.d, after + 1
        if i + 2 >= len(self.t) or self.t[i] - self.t[after] > 60:
            return
        m0 = (d["ao"][i] + d["bo"][i]) / 2
        risk = s * (m0 - stop)
        if risk <= 0:
            return
        if target is not None:
            R = s * (target - m0) / risk
            if R <= 0:
                return
        if until is not None:
            limit = until - self.ny[i]
            if limit <= 0:
                return
        x = exit_trade(d, i, s, stop, R, int(limit))
        if x:
            self.out.append((name, int(self.ny[i] // 86400), *(float(v / m0 * 1e4) for v in x)))


# ------------------------------------------------------------------ szabályok
def sneaky_pivot(m: Market):
    """The Rumers. 15 perces gyertyák; vonalak: előző napi csúcs és mélypont, és az azon túli következő fordulópontok."""
    b = m.bars(15)
    prev = []
    for day, ix in m.sessions(15, OPEN, CLOSE):
        if len(prev) >= 2 and len(ix) >= 4:
            hi, lo = prev[-1]
            above, below = [x for x, _ in prev[-21:-1] if x > hi], [y for _, y in prev[-21:-1] if y < lo]
            i, j = ix[0], ix[1]
            for s, lines, goal in ((1, [lo] + below[-1:], hi), (-1, [hi] + above[-1:], lo)):
                if any(b.l[i] <= x <= b.h[i] for x in lines) and s * (b.c[j] - b.o[j]) > 0:
                    trig, stop = (b.h[j], min(b.l[i], b.l[j])) if s > 0 else (b.l[j], max(b.h[i], b.h[j]))
                    k = m.cross(b.z[j] + 1, b.z[ix[min(5, len(ix) - 1)]] + 1, s, trig, stop)
                    if k is not None:
                        m.trade("The Rumers: Sneaky Pivot", k, s, stop, target=goal, until=day * 86400 + CLOSE)
        prev.append((b.h[ix].max(), b.l[ix].min()))


def casper(m: Market):
    """Casper SMC. Az első 5 perces gyertya sávja; 1 perces kitörés réssel (FVG), visszatérés a résbe, elnyelő gyertya; 3R."""
    b = m.bars(1)
    for day, ix in m.sessions(1, OPEN, OPEN + 3 * H):
        if len(ix) < 30:
            continue
        hi, lo = b.h[ix[:5]].max(), b.l[ix[:5]].min()
        for s in (1, -1):
            gap = None
            for i in ix[7:]:
                if gap is None:
                    g0, g1 = (b.h[i - 2], b.l[i]) if s > 0 else (b.l[i - 2], b.h[i])
                    if s * (g1 - g0) > 0 and s * (b.c[i] - (hi if s > 0 else lo)) > 0:
                        gap = (g0, g1, i)
                    continue
                g0, g1, born = gap
                if s * (b.c[i] - g0) < 0:
                    gap = None
                    continue
                p = i - 1
                touched = p > born and (b.l[p] <= g1 if s > 0 else b.h[p] >= g1)
                engulf = s * (b.c[i] - b.o[i]) > 0 and s * (b.c[i] - max(s * b.o[p], s * b.c[p]) * s) > 0 \
                    and s * (b.o[i] - min(s * b.o[p], s * b.c[p]) * s) <= 0
                if touched and engulf:
                    stop = min(b.l[p], b.l[i]) if s > 0 else max(b.h[p], b.h[i])
                    m.trade("Casper SMC: nyitó sáv + rés", b.z[i], s, stop, R=3, until=day * 86400 + CLOSE)
                    break


def data_trader(m: Market):
    """Data Trader. A nap első 4 órás gyertyájának sávja; 5 perces zárás kívül, majd vissza belülre: ellenirány, 2R."""
    b = m.bars(5)
    for day, ix in m.sessions(5, 0, 24 * H):
        first = ix[b.sec[ix] < 4 * H]
        if len(first) < 40:
            continue
        hi, lo = b.h[first].max(), b.l[first].min()
        side, ext = 0, 0.0
        for i in ix[len(first):]:
            c = b.c[i]
            if side == 0:
                side = 1 if c > hi else -1 if c < lo else 0
                ext = b.h[i] if side > 0 else b.l[i]
                continue
            ext = max(ext, b.h[i]) if side > 0 else min(ext, b.l[i])
            if lo <= c <= hi:
                m.trade("Data Trader: 4 órás sáv", b.z[i], -side, ext, R=2, until=day * 86400 + 24 * H)
                side = 0


def one_candle(m: Market):
    """ProRealAlgos. Az első 15 perces gyertya legalább a napi ATR negyede; 5 perces fordító gyertya a dobozon kívül,
    a nyitás utáni 90 percben; cél a doboz túloldala."""
    b, q, dd = m.bars(5), m.bars(15), m.bars(1440)
    a = dict(zip(dd.day.tolist(), np.r_[np.nan, atr(dd)[:-1]].tolist()))
    boxes = {day: ix[0] for day, ix in m.sessions(15, OPEN, OPEN + 900)}
    for day, ix in m.sessions(5, OPEN + 900, OPEN + 5400):
        k = boxes.get(day)
        if k is None or not q.h[k] - q.l[k] >= 0.25 * a.get(day, np.nan):
            continue
        s = -1 if q.c[k] > q.o[k] else 1
        edge, goal = (q.h[k], q.l[k]) if s < 0 else (q.l[k], q.h[k])
        for i in ix[1:]:
            rng, body = b.h[i] - b.l[i], abs(b.c[i] - b.o[i])
            outside = b.h[i] > edge if s < 0 else b.l[i] < edge
            wick = (min(b.o[i], b.c[i]) - b.l[i]) if s > 0 else (b.h[i] - max(b.o[i], b.c[i]))
            hammer = rng > 0 and wick >= 2 * body and wick >= 0.6 * rng
            engulf = s * (b.c[i] - b.o[i]) > 0 and s * (b.c[i - 1] - b.o[i - 1]) < 0 and s * (b.c[i] - b.o[i - 1]) > 0
            if outside and (hammer or engulf):
                stop, trig = (b.l[i], b.h[i]) if s > 0 else (b.h[i], b.l[i])
                x = b.z[i] if engulf else (m.cross(b.z[i] + 1, b.z[min(i + 1, len(b.z) - 1)] + 1, s, trig, stop))
                if x is not None:
                    m.trade("ProRealAlgos: One Candle", x, s, stop, target=goal, until=day * 86400 + CLOSE)
                    break


def micro_pullback(m: Market, hours=(OPEN, 11 * H), name="Ross Cameron: micro pullback, 9:30-11"):
    """Ross Cameron módszere a PickMyTrade számszerűsítésével: lendületes 1 perces gyertya, 1-3 gyertya pihenő
    legfeljebb 50% visszavétellel, belépés az új csúcson; 2R (Cameron 2:1 aránya)."""
    b = m.bars(1)
    e9, e20, av = ema(b.c, 9), ema(b.c, 20), atr(b)
    for _, ix in m.sessions(1, *hours):
        i = max(int(ix[0]), 30)
        while i <= ix[-1] - 1:
            r = b.h[i] - b.l[i]
            s = 1 if b.c[i] > b.o[i] else -1
            top = (b.c[i] - b.l[i]) / r if r > 0 else 0.5
            ok = (r > 0 and abs(b.c[i] - b.o[i]) >= 0.8 * av[i - 1] and (top if s > 0 else 1 - top) >= 0.75
                  and s * (e9[i] - e20[i]) > 0 and s * (e9[i] - e9[i - 1]) > 0)
            step = 1
            if ok:
                ext, floor = (b.h[i], b.h[i] - r / 2) if s > 0 else (b.l[i], b.l[i] + r / 2)
                deep = None
                for p in range(i + 1, min(i + 5, len(b.c))):
                    if deep is not None and s * (b.c[p] - ext) > 0:
                        deep = min(deep, b.l[p]) if s > 0 else max(deep, b.h[p])
                        m.trade(name, b.z[p], s, deep, R=2, limit=H)
                        step = p - i
                        break
                    e = b.l[p] if s > 0 else b.h[p]
                    if s * (e - floor) < 0 or p == i + 4:
                        break
                    if s * ((b.h[p] if s > 0 else b.l[p]) - ext) > 0:
                        break
                    deep = e if deep is None else (min(deep, e) if s > 0 else max(deep, e))
            i += step


def brooks_h2(m: Market, minutes=5, name="Al Brooks: második beszállás (H2/L2), 5 perc"):
    """Al Brooks. Trendben (EMA20 fölött, emelkedő EMA) a visszahúzódás második új gyertyacsúcsán, stop a mélypont alatt.
    A forrás célt nem ad; 1R-t használunk, ez a „scalp”."""
    b = m.bars(minutes)
    e = ema(b.c, 20)
    n = len(b.c)
    for s in (1, -1):
        hi, lo = (b.h, b.l) if s > 0 else (-b.l, -b.h)
        c, em = s * b.c, s * e
        top, count, deep, pulled = -np.inf, 0, np.inf, False
        for i in range(30, n - 1):
            if em[i] <= em[i - 5]:
                top, count, deep, pulled = -np.inf, 0, np.inf, False
                continue
            if hi[i] > top:
                top, count, deep, pulled = hi[i], 0, np.inf, False
                continue
            deep = min(deep, lo[i])
            if hi[i] < hi[i - 1]:
                pulled = True
            elif hi[i] > hi[i - 1] and pulled:
                count, pulled = count + 1, False
                if count == 2 and c[i - 1] > em[i - 1] - (top - deep) and deep < hi[i - 1]:
                    k = m.cross(b.a[i], b.z[i] + 1, s, s * hi[i - 1])
                    if k is not None:
                        m.trade(name, k, s, s * min(deep, lo[i - 1]), R=1)


def silver_bullet(m: Market):
    """ICT Silver Bullet. 3-4, 10-11, 14-15 óra (New York), 1 perc: az előző óra csúcsának vagy aljának kisöprése, majd
    ellenirányú rés (FVG); belépés a résbe visszatérve, stop a kisöprés mögött, cél 2R."""
    b = m.bars(1)
    for st in (3 * H, 10 * H, 14 * H):
        for day, ix in m.sessions(1, st, st + H):
            if ix[0] < 60 or len(ix) < 40:
                continue
            before = np.arange(ix[0] - 60, ix[0])
            hi, lo = b.h[before].max(), b.l[before].min()
            for s in (1, -1):
                ext, gap = None, None
                for i in ix:
                    if ext is None:
                        if (b.l[i] < lo) if s > 0 else (b.h[i] > hi):
                            ext = b.l[i] if s > 0 else b.h[i]
                        continue
                    if gap is None:
                        ext = min(ext, b.l[i]) if s > 0 else max(ext, b.h[i])
                        g0, g1 = (b.h[i - 2], b.l[i]) if s > 0 else (b.l[i - 2], b.h[i])
                        if s * (g1 - g0) > 0:
                            gap = g1
                        continue
                    k = m.cross(b.a[i], b.z[i] + 1, -s, gap)
                    if k is not None:
                        m.trade("ICT: Silver Bullet", k, s, ext, R=2)
                        break


def orb5(m: Market):
    """Zarattini és társai: az első 5 perces gyertya iránya, stop a másik oldala, cél 10R vagy a nap vége."""
    b = m.bars(5)
    for day, ix in m.sessions(5, OPEN, OPEN + 300):
        i = ix[0]
        s = 1 if b.c[i] > b.o[i] else -1
        m.trade("Zarattini: nyitó 5 perc iránya", b.z[i], s, b.l[i] if s > 0 else b.h[i], R=10, until=day * 86400 + CLOSE)


def graystone(m: Market):
    """Jason Graystone módszere másodlagos leírás alapján: egyórás emelkedő szerkezet, 50-61,8% visszahúzódás, 15 perces
    elnyelő gyertya, stop a mélypont alatt 0,25 ATR-rel, cél 1R; londoni idő (New York-i 3-11 óra)."""
    b = m.bars(15)
    av = atr(b)
    for _, ix in m.sessions(15, 3 * H, 11 * H):
        for i in ix:
            if i < 100:
                continue
            w = slice(i - 48, i + 1)                       # az utolsó 12 óra lengése
            for s in (1, -1):
                hi, lo = (b.h, b.l) if s > 0 else (-b.l, -b.h)
                o, c = s * b.o, s * b.c
                k = int(np.argmax(hi[w])) + i - 48
                if k <= i - 48 + 8 or k >= i - 1:
                    continue
                base = lo[i - 48:k].min()
                deep = lo[k:i + 1].min()
                r = (hi[k] - deep) / (hi[k] - base)
                before = slice(i - 96, i - 48)
                if not (0.5 <= r <= 0.618 and hi[k] > hi[before].max() and base > lo[before].min()):
                    continue
                if c[i] > o[i] and c[i - 1] < o[i - 1] and c[i] > o[i - 1]:
                    m.trade("Graystone: visszahúzódás + elnyelő gyertya", b.z[i], s, s * (deep - 0.25 * av[i]), R=1, limit=24 * H)


def coleman(m: Market):
    """Riley Coleman. Az első 90 percben, 1 perc: eső szerkezet (csökkenő csúcsok) után az előző fordulócsúcs áttörése,
    stop a legutóbbi mélypont alatt, 3R. A 15 perces szintek és a trendvonal kézi rajza nem kódolható, kimaradt."""
    b = m.bars(1)
    for day, ix in m.sessions(1, OPEN - H, OPEN + 5400):
        for s in (1, -1):
            hi, lo = (b.h, b.l) if s > 0 else (-b.l, -b.h)
            tops, dips = [], []
            for i in ix[4:]:
                k = i - 3                                  # forduló: két-két szomszédjánál szélsőbb, két gyertyával később tudjuk
                if hi[k] == hi[k - 2:k + 3].max():
                    tops.append(hi[k])
                if lo[k] == lo[k - 2:k + 3].min():
                    dips.append(lo[k])
                if b.sec[i] < OPEN or len(tops) < 2 or not dips or tops[-1] >= tops[-2] or hi[i] <= tops[-1]:
                    continue
                x = m.cross(b.a[i], b.z[i] + 1, s, s * tops[-1])
                if x is not None:
                    m.trade("Riley Coleman: szerkezettörés", x, s, s * dips[-1], R=3, until=day * 86400 + CLOSE)
                    tops = tops[-1:]


def macd200(m: Market):
    """TradingLab („86% win rate”). 200-as EMA iránya + MACD (12, 26, 9) keresztezés a nulla másik oldalán, stop a 200-as
    EMA-nál, 1,5R. A videó nem köti időtávhoz; 5 percen mérjük."""
    b = m.bars(5)
    big, line = ema(b.c, 200), ema(b.c, 12) - ema(b.c, 26)
    sig = ema(line, 9)
    for i in range(220, len(b.c) - 1):
        for s in (1, -1):
            if s * (b.c[i] - big[i]) > 0 and s * line[i] < 0 and s * (line[i] - sig[i]) > 0 >= s * (line[i - 1] - sig[i - 1]):
                m.trade("TradingLab: MACD + 200 EMA, 5 perc", b.z[i], s, big[i], R=1.5, limit=24 * H)


RULES = (coleman, macd200, sneaky_pivot, casper, data_trader, one_candle, micro_pullback,
         lambda m: micro_pullback(m, (3 * H, CLOSE), "Micro pullback, egész nap"), brooks_h2,
         lambda m: brooks_h2(m, 1, "Al Brooks: második beszállás, 1 perc"), silver_bullet, orb5, graystone)


def run(folder: Path) -> dict:
    utc = (folder / "utc").exists()
    rows, lines = [], []

    def say(x=""):
        print(x, flush=True)
        lines.append(x)

    for sym, d in load(folder).items():
        m = Market(d, utc)
        for f in RULES:
            f(m)
        fee = COMMISSION_BP["index" if group(sym) == "index" else "egyeb"]
        rows += [(sym, *r, r[3] - fee) for r in m.out]
        print(f"{sym}: {len(m.out)} kötés", file=sys.stderr, flush=True)
    res = []
    if rows:
        sym, name, day = (np.array([r[k] for r in rows]) for k in range(3))
        gross, net, risk, netc = (np.array([r[k] for r in rows], float) for k in range(3, 7))
        for nm in sorted(set(name)):
            for sy in ("mind", *sorted(set(sym))):
                k = (name == nm) & ((sym == sy) | (sy == "mind"))
                if k.sum() < 20:
                    continue
                r = netc[k] / risk[k]
                row = {"szabaly": nm, "piac": sy, "kotes": int(k.sum()), "nyero%": round(float((netc[k] > 0).mean() * 100), 1),
                       "brutto_bp": round(float(gross[k].mean()), 2), "t_brutto": round(day_t(day[k], gross[k]), 1),
                       "netto_bp": round(float(netc[k].mean()), 2), "t_netto": round(day_t(day[k], netc[k]), 1),
                       "netto_R": round(float(np.median(risk[k]) and (netc[k].sum() / risk[k].sum())), 3),
                       "kockazat_bp": round(float(np.median(risk[k])), 1), "atlag_R": round(float(np.clip(r, -5, 10).mean()), 3)}
                res.append(row)
                say(f"{nm:46s} {sy:10s} {row['kotes']:6d} kötés | nyerő {row['nyero%']:4.1f}% | bruttó {row['brutto_bp']:+6.2f} bp "
                    f"(t {row['t_brutto']:+.1f}) | költség után {row['netto_bp']:+6.2f} bp (t {row['t_netto']:+.1f}) | kockázat {row['kockazat_bp']} bp")
    (folder / "oktatok.txt").write_text("\n".join(lines), encoding="utf-8")
    (folder / "oktatok.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"sorok": res}


if __name__ == "__main__":
    run(Path(sys.argv[1]))
