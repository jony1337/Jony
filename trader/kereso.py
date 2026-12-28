"""Széles kereső rövid távú (néhány órától két napig tartó) kötésekre.

    python -m trader.kereso letolt adat\\rovid           # M15 és H1 gyertyák az MT5-ből (csak olvas, nem köt)
    python -m trader.kereso teszt  adat\\rovid --ido M15 # eredmény: kereso_M15.txt és .json, jelöltek: jeloltek_M15.npz

Elvek:
- az idő első fele KERESÉS, a következő negyede MEGERŐSÍTÉS, az utolsó negyede ZÁRÓVIZSGA. A záróvizsga adatát csak
  a már rögzített jelöltek látják, és a jelöltek listája utólag nem változik;
- minden jelzés a gyertya zárásakor ismert, a kötés a következő gyertya nyitóárán történik, piaconként és
  szabályonként egyszerre egy pozíció lehet;
- költség: oda-vissza spread és jutalék (reális minimummal), éjszakánként swap, stopnál fél spread csúszás;
- ha egy gyertyán belül a stop és a cél is teljesülhetett, a stop számít;
- a t-érték napi összegekből készül, hogy az együtt mozgó kötések ne számítsanak külön bizonyítéknak.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from .piacteszt import DAY, Bars, _rates, classify, load, nights, roll, sma

MARKETS = ("EURUSD GBPUSD USDJPY AUDUSD NZDUSD USDCAD USDCHF EURJPY GBPJPY AUDJPY EURGBP EURCHF EURAUD GBPAUD CADJPY "
           "XAUUSD XAGUSD XPTUSD XPDUSD US500 USTEC USTECH100M US30 US2000 DE40 GER40 JPN225 UK100 EUSTX50 FRA40 "
           "XTIUSD XBRUSD").split()
STEP = {"M15": 900, "H1": 3600}
HOLD_H = (1, 4, 24, 48)                       # leghosszabb tartás órában
EXITS = {"stop 1, cél 2": (1.0, 2.0), "csak stop és idő": (1.5, math.inf)}     # a várható elmozdulás egységében
TRENDS = ("", "trenddel", "trend ellen")
VOLS = ("", "élénk piac", "csendes piac")
SEARCH_T, CONFIRM_T, MIN_TRADES = 3.0, 1.5, 100
TOP = 100                                     # ennyi legjobb keresési eredményt követünk tájékoztatásul
SERVER_NY = 7                                 # a szerveridő New York + 7 óra


def download(out: Path) -> None:
    import MetaTrader5 as mt5

    if not mt5.initialize():
        raise SystemExit(f"MT5 inicializálás sikertelen: {mt5.last_error()}")
    try:
        out.mkdir(parents=True, exist_ok=True)
        spec_file = out / "specs.json"
        specs = json.loads(spec_file.read_text()) if spec_file.exists() else {}
        for name in MARKETS:
            i = mt5.symbol_info(name)
            cls = classify(name, i.path, i.trade_calc_mode) if i else None
            if cls is None or (name in specs and (out / f"{name}.M15.npz").exists()):
                continue
            was_visible = i.visible
            if not was_visible and not mt5.symbol_select(name, True):
                continue
            got = []
            for tf, code in (("M15", mt5.TIMEFRAME_M15), ("H1", mt5.TIMEFRAME_H1)):
                r = _rates(mt5, name, code, 99_000)
                if r is None or len(r) < 8000:
                    continue
                np.savez_compressed(out / f"{name}.{tf}.npz", t=r["time"], o=r["open"], h=r["high"], l=r["low"],
                                    c=r["close"], spread=r["spread"] * i.point)
                got.append(f"{tf} {len(r)}")
            i = mt5.symbol_info(name)
            specs[name] = {"cls": cls, "path": i.path, "point": i.point, "contract": i.trade_contract_size,
                           "swap_mode": i.swap_mode, "swap_long": i.swap_long, "swap_short": i.swap_short,
                           "profit_ccy": i.currency_profit, "base_ccy": i.currency_base, "vol_min": i.volume_min,
                           "vol_step": i.volume_step, "trade_mode": i.trade_mode}
            if not was_visible:
                mt5.symbol_select(name, False)
            spec_file.write_text(json.dumps(specs, indent=1))
            print(name, cls, ", ".join(got), flush=True)
    finally:
        mt5.shutdown()


# ------------------------------------------------------------------ jelzések
def _first(s: np.ndarray) -> np.ndarray:
    """Csak az állapot kezdete jelzés, a folytatása nem."""
    return np.where(s != np.r_[0, s[:-1]], s, 0).astype(np.int8)


def _once_a_day(s: np.ndarray, t: np.ndarray) -> np.ndarray:
    ix = np.flatnonzero(s)
    _, k = np.unique(t[ix] // DAY, return_index=True)
    out = np.zeros(len(s), np.int8)
    out[ix[k]] = s[ix[k]]
    return out


def _sigma(c, n):
    r = np.diff(np.log(c), prepend=np.log(c[0]))
    return np.sqrt(np.maximum(sma(r * r, n), 1e-14))


def signals(b: Bars, step: int, partners: list[tuple[np.ndarray, int]] = ()) -> dict[str, np.ndarray]:
    """Irány a gyertya zárásakor (+1, -1, 0). A fordított irányt a kereső minden szabálynál külön kipróbálja."""
    t, o, h, l, c = b.t, b.o, b.h, b.l, b.c
    n = len(c)
    lc = np.log(c)
    r = np.diff(lc, prepend=lc[0])
    per_h, day_n = 3600 // step, DAY // step
    sig = _sigma(c, 5 * day_n)
    end = t % DAY + step                      # a gyertya zárásának napi ideje (szerveridő)
    day = t // DAY
    out: dict[str, np.ndarray] = {}

    def at(hour: float, s) -> np.ndarray:
        return np.where(end == int(hour * 3600), s, 0)

    def back(k):
        return lc - np.r_[np.full(k, np.nan), lc[:-k]]

    # nyitósáv-kitörés: az első fél vagy egy óra sávja, kitörés a következő négy órában
    ds = np.flatnonzero(np.r_[True, day[1:] != day[:-1]])
    de = np.r_[ds[1:], n]
    for name, hour in (("tokiói", 3), ("londoni", 10), ("New York-i", 15), ("amerikai tőzsde", 16.5)):
        for minutes in (30, 60):
            if hour * 3600 % step or minutes * 60 < step:
                continue
            s = np.zeros(n, np.int8)
            a0, k = int(hour * 3600), minutes * 60 // step
            for x, y in zip(ds, de):
                i = x + int(np.searchsorted(t[x:y] % DAY, a0))
                j = min(i + k + 4 * per_h, y)
                if i + k >= j or t[i] % DAY != a0:
                    continue
                hi, lo = h[i:i + k].max(), l[i:i + k].min()
                q = np.flatnonzero((c[i + k:j] > hi) | (c[i + k:j] < lo))
                if len(q):
                    s[i + k + q[0]] = 1 if c[i + k + q[0]] > hi else -1
            out[f"{name} nyitás {minutes} perces sávjának kitörése"] = s

    # előző napi és heti szélső ár
    dh, dl = np.maximum.reduceat(h, ds), np.minimum.reduceat(l, ds)
    di = np.repeat(np.arange(len(ds)), de - ds)
    for name, m in (("előző nap", 1), ("előző öt nap", 5)):
        ph, pl = roll(dh, m, np.max)[di], roll(dl, m, np.min)[di]
        out[f"{name} szélső árának áttörése"] = _once_a_day(np.where(c > ph, 1, np.where(c < pl, -1, 0)), t)
    for name, m in (("egynapos", day_n), ("ötnapos", 5 * day_n)):
        out[f"{name} csatorna kitörése"] = _first(np.where(c > roll(h, m, np.max), 1, np.where(c < roll(l, m, np.min), -1, 0)))

    # eltávolodás az átlagtól
    for name, m in (("egynapos", day_n), ("ötnapos", 5 * day_n)):
        z = (lc - sma(lc, m)) / (sig * math.sqrt(m / 3))
        for thr in (2, 3):
            out[f"{name} átlagtól {thr} szórásnyira"] = _first(np.where(z > thr, 1, np.where(z < -thr, -1, 0)))

    # lökések
    prev = np.r_[np.nan, sig[:-1]]
    for thr in (3, 5):
        out[f"egyetlen {thr} szórásos gyertya"] = np.where(np.abs(r) > thr * prev, np.sign(r), 0).astype(np.int8)
    same = np.sign(r)
    run = same * ((same == np.r_[0, same[:-1]]) & (same == np.r_[0, 0, same[:-2]]) & (same == np.r_[0, 0, 0, same[:-3]]))
    out["négy azonos irányú gyertya"] = _first(run)
    move4 = back(4 * per_h) / (prev * math.sqrt(4 * per_h))
    out["erős négyórás lökés"] = _first(np.where(np.abs(move4) > 2, np.sign(move4), 0))

    # gazdasági hírek szokásos időpontja: csak ha az adott gyertya az elmúlt 60 nap ugyanilyen gyertyájánál jóval nagyobb
    for name, hour in (("8:30-as amerikai adatok", 15.5), ("10 órás amerikai adatok", 17), ("Fed-időpont", 21)):
        ix = np.flatnonzero(t % DAY == int(hour * 3600) // step * step)
        s = np.zeros(n, np.int8)
        if len(ix) > 100:
            a = np.abs(r[ix])
            base = np.r_[np.full(60, np.nan), [np.median(a[i - 60:i]) for i in range(60, len(a))]]
            s[ix] = np.where(a > 3 * base, np.sign(r[ix]), 0)
        out[f"nagy mozgás: {name}"] = s
        if hour == 15.5:
            d = t.astype("datetime64[s]").astype("datetime64[D]")
            first_friday = ((day + 3) % 7 == 4) & ((d - d.astype("datetime64[M]")).astype(int) < 7)
            out["amerikai munkaügyi jelentés iránya"] = np.where(first_friday & (t % DAY == int(hour * 3600) // step * step),
                                                                np.sign(r), 0).astype(np.int8)

    # napon belüli lendület, napzárás, fixing
    def since(hour_from: float):
        """Elmozdulás az utolsó, adott órakor záruló gyertya óta."""
        j = np.maximum.accumulate(np.where(end == int(hour_from * 3600), np.arange(n), -1))
        return np.where(j >= 0, lc - lc[np.maximum(j, 0)], 0.0)
    ov, ny = since(23), since(15)
    first_half = np.maximum.accumulate(np.where(end == 17 * 3600, np.arange(n), -1))
    out["első félóra iránya, egész napra"] = at(17, np.sign(ov)).astype(np.int8)
    out["első félóra iránya, a tőzsdezárás előtt"] = at(22 if step > 1800 else 22.5,
                                                    np.sign(np.where(first_half >= 0, ov[np.maximum(first_half, 0)], 0))).astype(np.int8)
    out["londoni fixing előtti mozgás"] = at(18, np.sign(ny)).astype(np.int8)
    out["napi mozgás a tőzsdezáráskor"] = at(23, np.sign(since(16 if step > 1800 else 16.5))).astype(np.int8)

    # puszta napszak: emelkedik-e rendszeresen
    for hour in (3, 6, 9, 10, 12, 15, 17, 18, 20, 23):
        out[f"mindig vesz szerveridő {hour} órakor"] = at(hour, np.ones(n)).astype(np.int8)

    # hétvégi rés
    gap = np.r_[0.0, np.log(o[1:] / c[:-1])]
    wk = np.r_[False, np.diff(t) > 1.5 * DAY]
    out["hétvégi rés"] = np.where(wk & (np.abs(gap) > 3 * prev), np.sign(gap), 0).astype(np.int8)

    # együtt mozgó piacok: a társ elmozdult, ez még nem; illetve a kettő szétnyílt
    for k, (pc, sg) in enumerate(partners, 1):
        plc = np.log(pc) * sg
        psig = np.sqrt(np.maximum(sma(np.nan_to_num(np.diff(plc, prepend=np.nan)) ** 2, 5 * day_n), 1e-14))
        for hours in (1, 4):
            m = hours * per_h
            pm = (plc - np.r_[np.full(m, np.nan), plc[:-m]]) / (psig * math.sqrt(m))
            own = back(m) / (sig * math.sqrt(m))
            lead = np.where((np.abs(pm) > 2) & (own * np.sign(pm) < 0.5), np.sign(pm), 0)
            out[f"{k}. társpiac {hours} órás előreszaladása"] = _first(np.nan_to_num(lead))
        # a két piac szórásával normált hozamok különbségének összege: nincs benne jövőbeli skálázás
        pr = np.nan_to_num(np.diff(plc, prepend=np.nan))
        g = np.cumsum(np.nan_to_num(r / prev) - np.nan_to_num(pr / np.r_[np.nan, psig[:-1]]))
        m = 5 * day_n
        sd = np.sqrt(np.maximum(sma(g * g, m) - sma(g, m) ** 2, 1e-9))
        z = (g - sma(g, m)) / sd
        out[f"szétnyílás a(z) {k}. társpiactól"] = _first(np.where(np.abs(np.nan_to_num(z)) > 2, np.sign(z), 0))
    return out


# ------------------------------------------------------------------ kötések kimenetele
def outcomes(b: Bars, step: int, hold: int, stop_u: float, target_u: float) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Minden gyertyára: mi lett volna a nettó eredmény, ha a zárásakor +1 vagy -1 jelzés érkezik, és mikor zárul a kötés."""
    n = len(b.c)
    u = _sigma(b.c, 5 * DAY // step) * math.sqrt(hold)
    valid = np.arange(n) < n - hold - 1
    valid &= np.isfinite(u)
    ix = np.flatnonzero(valid)
    out = {}
    for d in (1, -1):
        net, ex = np.full(n, np.nan), np.full(n, n, np.int64)
        for part in np.array_split(ix, max(1, len(ix) * hold // 4_000_000)):
            if not len(part):
                continue
            e = part + 1
            win = e[:, None] + np.arange(hold)[None, :]
            entry = b.o[e]
            stop = entry * (1 - d * stop_u * u[part])
            hs = (b.l[win] <= stop[:, None]) if d > 0 else (b.h[win] >= stop[:, None])
            js = np.where(hs.any(1), hs.argmax(1), hold)
            if math.isfinite(target_u):
                target = entry * (1 + d * target_u * u[part])
                ht = (b.h[win] >= target[:, None]) if d > 0 else (b.l[win] <= target[:, None])
                jt = np.where(ht.any(1), ht.argmax(1), hold)
            else:
                target, jt = np.full(len(part), np.nan), np.full(len(part), hold)
            stopped, hit = (js < hold) & (js <= jt), jt < js
            j = np.minimum(np.minimum(js, jt), hold - 1)
            x = e + j
            px = b.c[x].copy()
            worse = np.minimum(stop, b.o[x]) if d > 0 else np.maximum(stop, b.o[x])      # résnél a nyitóáron zár
            px[stopped] = worse[stopped]
            px[hit] = target[hit]
            nts = b.t[x] // DAY - b.t[e] // DAY
            out_half = b.half[x] * np.where(stopped, 2.0, 1.0)
            net[part] = d * (px / entry - 1) - b.half[e] - out_half + (b.swap[0] if d > 0 else b.swap[1]) * nts
            ex[part] = x
        out[d] = (net, ex)
    return out


def take(s: np.ndarray, ex: dict[int, np.ndarray]) -> np.ndarray:
    """Egyszerre egy pozíció: amíg egy kötés él, az új jelzés elveszik."""
    ix = np.flatnonzero(s)
    x = np.where(s[ix] > 0, ex[1][ix], ex[-1][ix]).tolist()
    keep, free = [], -1
    for k, i in enumerate(ix.tolist()):
        if i >= free:
            keep.append(k)
            free = x[k]
    return ix[keep]


def day_t(day: np.ndarray, x: np.ndarray) -> tuple[float, float, int]:
    """(átlag kötésenként, napi összegekből számolt t-érték, kötésszám)"""
    if len(x) < 2:
        return 0.0, 0.0, len(x)
    _, inv = np.unique(day, return_inverse=True)
    s = np.bincount(inv, x)
    sd = s.std(ddof=1) if len(s) > 1 else 0.0
    return float(x.mean()), float(s.mean() / sd * math.sqrt(len(s))) if sd > 0 else 0.0, len(x)


# ------------------------------------------------------------------ keresés
def splits(bars: list[Bars]) -> tuple[int, int]:
    # a piacok kezdetének mediánja, hogy egyetlen hosszú múltú piac ne tolja el a határokat
    a, z = float(np.median([b.t[0] for b in bars])), max(b.t[-1] for b in bars)
    return int(a + (z - a) * 0.5), int(a + (z - a) * 0.75)


def partners_of(bars: list[Bars], t1: int) -> dict[str, list[tuple[str, int]]]:
    """A két legszorosabban együtt mozgó piac, kizárólag a keresési időszak hozamaiból."""
    grid = np.unique(np.concatenate([b.t[b.t < t1] for b in bars]))
    m = np.full((len(bars), len(grid)), np.nan)
    for k, b in enumerate(bars):
        w = b.t < t1
        m[k, np.searchsorted(grid, b.t[w])] = np.diff(np.log(b.c[w]), prepend=np.nan)
    res = {}
    for k, b in enumerate(bars):
        cc = []
        for q, p in enumerate(bars):
            ok = np.isfinite(m[k]) & np.isfinite(m[q])
            if q != k and ok.sum() > 2000:
                cc.append((float(np.corrcoef(m[k][ok], m[q][ok])[0, 1]), p.sym))
        cc.sort(key=lambda x: -abs(x[0]))
        res[b.sym] = [(s, 1 if c > 0 else -1) for c, s in cc[:2] if abs(c) > 0.4]
    return res


def aligned(b: Bars, p: Bars) -> np.ndarray:
    ix = np.minimum(np.searchsorted(p.t, b.t), len(p.t) - 1)
    return np.where(p.t[ix] == b.t, p.c[ix], np.nan)


def filters(b: Bars, step: int) -> dict[tuple[str, str], np.ndarray]:
    """(trend, élénkség) -> mely irány engedett: 2 = mindkettő, 1/-1 = csak az, 0 = egyik sem."""
    day_n = DAY // step
    up = np.sign(b.c - sma(b.c, 20 * day_n))
    fast, slow = _sigma(b.c, day_n), _sigma(b.c, 20 * day_n)
    res = {}
    for tr in TRENDS:
        for v in VOLS:
            f = np.full(len(up), 2.0) if not tr else np.nan_to_num(up if tr == "trenddel" else -up)
            if v:
                f = np.where((fast > slow) if v == "élénk piac" else (fast < slow), f, 0)
            res[tr, v] = f
    return res


def collect(bars: list[Bars], step: int, log=print):
    """Kulcs -> piaconként (piac, nap, belépési idő, eredmény). A fordított irány külön kulcs."""
    t1, _ = splits(bars)
    part = partners_of(bars, t1)
    by = {b.sym: b for b in bars}
    res: dict[tuple, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for b in bars:
        sigs = signals(b, step, [(aligned(b, by[p]), sg) for p, sg in part[b.sym]])
        fl = filters(b, step)
        for hh in HOLD_H:
            for ename, (su, tu) in EXITS.items():
                oc = outcomes(b, step, hh * 3600 // step, su, tu)
                ex = {d: oc[d][1] for d in oc}
                for name, s0 in sigs.items():
                    for turn in (1, -1):
                        s1 = s0 * turn
                        for (tr, v), f in fl.items():
                            s = np.where((f == 2) | (f == s1), s1, 0)
                            s[~np.isfinite(oc[1][0])] = 0
                            ix = take(s, ex)
                            if len(ix) < 10:
                                continue
                            x = np.where(s[ix] > 0, oc[1][0][ix], oc[-1][0][ix])
                            key = (name, "követi" if turn > 0 else "ellene megy", tr, v, hh, ename)
                            res.setdefault(key, {})[b.sym] = (b.t[ix + 1], x)
        log(f"{b.sym}: kész", flush=True)
    return res, part


def pools(bars: list[Bars]) -> dict[str, list[str]]:
    g: dict[str, list[str]] = {}
    for b in bars:
        g.setdefault("csoport: " + {"deviza-fo": "deviza", "index": "index", "nemesfem": "nemesfém"}.get(b.cls, b.cls), []).append(b.sym)
        g[b.sym] = [b.sym]
    g["minden piac"] = [b.sym for b in bars]
    return {k: v for k, v in g.items() if len(v) > 1 or not k.startswith(("csoport", "minden"))}


def search(bars: list[Bars], step: int, log=print) -> dict:
    t1, t2 = splits(bars)
    res, part = collect(bars, step, log)
    tried, first, cands = 0, 0, []
    ranked = []                                         # tájékoztató: a keresés legjobbjai mire mennek később
    for key, per in res.items():
        for pool, syms in pools(bars).items():
            have = [s for s in syms if s in per]
            if not have or (len(syms) > 1 and len(have) < 2):
                continue
            t = np.concatenate([per[s][0] for s in have])
            x = np.concatenate([per[s][1] for s in have])
            limit = key[4] * 3600                       # a szakaszhatáron átnyúló kötés egyik szakaszba sem kerül
            a = t < t1 - limit
            if a.sum() < MIN_TRADES:
                continue
            tried += 1
            m1, tv1, n1 = day_t(t[a] // DAY, x[a])
            ranked.append((tv1, key, pool, t, x))
            if len(ranked) > 4000:
                ranked = sorted(ranked, key=lambda q: -q[0])[:TOP]
            if tv1 < SEARCH_T:
                continue
            first += 1
            q = (t >= t1) & (t < t2 - limit)
            m2, tv2, n2 = day_t(t[q] // DAY, x[q])
            if tv2 < CONFIRM_T or n2 < MIN_TRADES // 4:
                continue
            cands.append({"szabaly": key, "piac": pool, "kereses": [m1, tv1, n1], "megerosites": [m2, tv2, n2], "_t": t, "_x": x})
    # a jelöltek listája itt lezárul; csak ezután nyílik ki a záróvizsga
    for c in cands:
        q = c["_t"] >= t2
        m3, tv3, n3 = day_t(c["_t"][q] // DAY, c["_x"][q])
        c["zarovizsga"] = [m3, tv3, n3]
    ranked = sorted(ranked, key=lambda q: -q[0])[:TOP]
    later = [day_t(t[t >= t1] // DAY, x[t >= t1])[0] for _, _, _, t, x in ranked]
    top = {"db": len(ranked), "kereses_t": [round(q[0], 2) for q in ranked[:5]],
           "kesobb_pluszos": sum(m > 0 for m in later), "kesobb_atlag_bp": round(1e4 * float(np.mean(later)), 2) if later else 0.0}
    need = _bonferroni(len(cands))
    cands.sort(key=lambda c: -(c["kereses"][1] + c["megerosites"][1]))
    return {"probalt": tried, "elso_szuron": first, "jeloltek": cands, "kell_t": need, "t1": t1, "t2": t2, "tarsak": part,
            "legjobbak": top}


def _bonferroni(k: int) -> float:
    """Egyoldali 5%-os küszöb k egyidejű próbára (normális közelítés)."""
    if k < 1:
        return 0.0
    lo, hi = 0.0, 8.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if 0.5 * math.erfc(mid / math.sqrt(2)) > 0.05 / k else (lo, mid)
    return hi


def basket(cands: list[dict], t2: int) -> tuple[float, float, int]:
    """Az összes jelölt együtt a záróvizsgán, naponként egyenlő súllyal: egyetlen, sokkal élesebb próba."""
    if not cands:
        return 0.0, 0.0, 0
    d = np.concatenate([c["_t"][c["_t"] >= t2] // DAY for c in cands])
    x = np.concatenate([c["_x"][c["_t"] >= t2] for c in cands])
    return day_t(d, x)


def report(r: dict, tf: str, bars: list[Bars], bad: list[str]) -> str:
    day = lambda t: str(np.datetime64(int(t), "s"))[:10]
    a, z = min(b.t[0] for b in bars), max(b.t[-1] for b in bars)
    c = r["jeloltek"]
    ok = [x for x in c if x["zarovizsga"][1] >= max(r["kell_t"], 0.01)]
    plus = sum(x["zarovizsga"][0] > 0 for x in c)
    L = [f"=== Széles kereső, {tf} gyertyák, {len(bars)} piac ===", "piacok: " + ", ".join(b.sym for b in bars),
         "kihagyva: " + ("; ".join(bad) or "-"),
         f"keresés {day(a)} - {day(r['t1'])}, megerősítés - {day(r['t2'])}, záróvizsga - {day(z)}",
         f"kipróbált szabály és piac: {r['probalt']}; keresésen átment (t >= {SEARCH_T}): {r['elso_szuron']}; "
         f"megerősítésen is (t >= {CONFIRM_T}): {len(c)}",
         f"záróvizsgán pluszos: {plus} / {len(c)}; bizonyított (t >= {r['kell_t']:.2f}): {len(ok)}"]
    m, tv, n = basket(c, r["t2"])
    L.append(f"az összes jelölt együtt a záróvizsgán: {m * 1e4:+.2f} bp kötésenként, t {tv:+.2f}, {n} kötés")
    q = r["legjobbak"]
    L.append(f"tájékoztató: a keresés {q['db']} legjobbja (t: {q['kereses_t']}) a keresés után átlagosan "
             f"{q['kesobb_atlag_bp']:+.2f} bp kötésenként, {q['kesobb_pluszos']} lett pluszos")
    L += ["", "jelöltek (átlag nettó bp kötésenként / t / kötésszám: keresés | megerősítés | záróvizsga)"]
    for x in c[:60]:
        k = x["szabaly"]
        f = lambda v: f"{v[0] * 1e4:+7.2f} / {v[1]:+5.2f} / {v[2]:5d}"
        L.append(f"  {x['piac']:18s} {k[0]}, {k[1]}{', ' + k[2] if k[2] else ''}{', ' + k[3] if k[3] else ''}, max {k[4]} óra, {k[5]}: "
                 f"{f(x['kereses'])} | {f(x['megerosites'])} | {f(x['zarovizsga'])}")
    return "\n".join(L)


def main(argv=None) -> int:
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(prog="trader.kereso")
    p.add_argument("mit", choices=("letolt", "teszt"))
    p.add_argument("mappa", type=Path)
    p.add_argument("--ido", choices=tuple(STEP), default="M15")
    a = p.parse_args(argv)
    if a.mit == "letolt":
        download(a.mappa)
        return 0
    bars, bad = load(a.mappa, a.ido)
    if not bars:
        raise SystemExit("nincs használható adat")
    r = search(bars, STEP[a.ido])
    txt = report(r, a.ido, bars, bad)
    print(txt)
    (a.mappa / f"kereso_{a.ido}.txt").write_text(txt, encoding="utf-8")
    np.savez_compressed(a.mappa / f"jeloltek_{a.ido}.npz", **{f"{i}_{q}": c[q] for i, c in enumerate(r["jeloltek"]) for q in ("_t", "_x")})
    slim = {**r, "jeloltek": [{k: v for k, v in c.items() if not k.startswith("_")} for c in r["jeloltek"]]}
    (a.mappa / f"kereso_{a.ido}.json").write_text(json.dumps(slim, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
