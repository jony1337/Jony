"""Széles piacteszt: a szakirodalomból ismert intézményi módszerek ellenőrzése az MT5 összes érdemi piacán.

    python -m trader.piacteszt letolt adat\\piac        # adat az MT5-ből (csak olvas, nem köt)
    python -m trader.piacteszt atvesz adat\\regi --honnan adat   # vagy a korábban mentett CSV-kből, MT5 nélkül
    python -m trader.piacteszt teszt  adat\\piac        # tesztek, a végén eredmeny.txt és eredmeny.json

Elvek:
- a szabályok ELŐRE rögzítettek (irodalmi alapértékek), nincs paraméterkeresés az adaton;
- döntés a záróáron, kötés a következő gyertya nyitóárán;
- költség: a gyertya spreadje, de legalább az eszközosztály reális minimuma (a demó spread túl szép), plusz a mai swap;
- az időszakot kettévágjuk, mindkét fél látszik. Sok teszt fut, ezért |t| < 3 nem bizonyíték.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DAY = 86400
G10 = ("EUR", "GBP", "AUD", "NZD", "USD", "CAD", "CHF", "JPY")
# A Nasdaq-100 nagyjai a 2010-es évek elejéről (nem a mai nyertesek), hogy kisebb legyen a túlélési torzítás.
STOCKS = ("AAPL MSFT GOOG AMZN INTC CSCO QCOM ORCL AMGN GILD CMCSA COST SBUX EBAY TXN ADBE BIIB ADP AMAT CTSH PCAR "
          "INTU BIDU NVDA MU PAYX ROST FAST KLAC LRCX EA EXPD VOD CHKP NTAP WDC").split()
# Ezeknek a 2015 előtti órás adata egy órával el van csúszva a többi piachoz képest.
# ezeknek a piacoknak az órás adata a megadott napig (részben) egy órával elcsúszott
SHIFTED_BEFORE = {"CADJPY": "2015-01-01", "GBPAUD": "2015-01-01", "EUSTX50": "2022-04-01", "FRA40": "2022-04-01",
                  "JPN225": "2022-04-01", "USTECH100M": "2022-04-01"}
H1_CORE = ("XAUUSD XAGUSD EURUSD GBPUSD USDJPY AUDUSD USDCAD USDCHF EURJPY GBPJPY "
           "US500 USTEC US30 DE40 DE30 GER40 JPN225 EUSTX50 STOXX50 UK100 XTIUSD XBRUSD").split()
# legkisebb elfogadott teljes spread, bázispontban (0,01%)
FLOOR_BP = {"deviza-fo": 1.0, "deviza-egzotikus": 5.0, "index": 1.5, "nemesfem": 2.0, "nyersanyag": 5.0, "reszveny": 3.0}

INDUSTRIAL = ("XALUSD", "XCUUSD", "XPBUSD", "XNIUSD", "ALUMINIUM", "COPPER", "LEAD", "NICKEL")      # ipari fémek
ROLLOVER_X = 5      # napváltás körüli spread a szokásos minimum hányszorosa
# A napi gyertya nyitása maga a napváltás, a hétvége utáni nyitásé pedig ennél is tágabb: 14 egzotikus pár perces
# adatain a hétfői nyitó spread 13-119 bp volt. (napi nyitás, hétvége vagy szünet utáni nyitás) szorzó:
OPEN_X_FX, OPEN_X = (ROLLOVER_X, 12), (2, 3)
MAX_CARRY = 0.20    # ennél nagyobb éves swap-jóváírást nem hiszünk el
BAD_SWAP = 1.00     # ennél nagyobb éves swap-levonás hibás adat


# ------------------------------------------------------------------ letöltés
def classify(name: str, path: str, calc_mode: int) -> str | None:
    p, n = path.lower(), name.upper()
    if p.startswith("nasdaq"):          # a WTI, XAUG stb. itt részvény vagy ETF, nem olaj és nem arany
        return "reszveny" if n in STOCKS else None
    if n[:3] in ("XAU", "XAG", "XPT", "XPD"):
        return "nemesfem"
    if n.startswith(("XTI", "XBR", "XNG", "WTI", "BRENT", "NGAS")) or "energ" in p or "commod" in p:
        return "nyersanyag"
    if len(n) == 6 and ("forex" in p or calc_mode in (0, 5)):
        return "deviza-fo" if n[:3] in G10 and n[3:] in G10 else "deviza-egzotikus"
    if p.startswith(("ind", "cash ind")) or "indic" in p or "indexes" in p:
        return "index"
    return "reszveny" if n in STOCKS else None


def _rates(mt5, sym: str, tf: int, want: int):
    """A terminál a háttérben tölti az előzményt: addig kérjük újra, amíg a darabszám nem nő tovább."""
    best = None
    for n in (want, want // 2, want // 4, 1000):
        last = -1
        for _ in range(8):
            r = mt5.copy_rates_from_pos(sym, tf, 1, n)
            k = 0 if r is None else len(r)
            if k and (best is None or k > len(best)):
                best = r
            if k and k == last:
                break
            last = k
            time.sleep(0.7)
        if best is not None:
            break
    return best


def download(out: Path, h1_bars: int = 50_000) -> None:
    import MetaTrader5 as mt5

    if not mt5.initialize():
        raise SystemExit(f"MT5 inicializálás sikertelen: {mt5.last_error()}")
    try:
        out.mkdir(parents=True, exist_ok=True)
        spec_file = out / "specs.json"
        specs: dict[str, dict] = json.loads(spec_file.read_text()) if spec_file.exists() else {}
        for s in mt5.symbols_get():
            cls = "nyersanyag" if s.path.startswith("Metals") and s.name.upper() in INDUSTRIAL else classify(s.name, s.path, s.trade_calc_mode)
            # a letiltott indexek előzménye kutatáshoz jó; az eredmény külön jelzi, hogy most nem kereskedhetők
            if cls is None or (s.trade_mode == 0 and cls != "index"):
                continue
            if s.name in specs and (out / f"{s.name}.D1.npz").exists():
                continue                      # újrafuttatáskor csak a hiányzókat tölti le
            was_visible = s.visible
            if not was_visible and not mt5.symbol_select(s.name, True):
                continue
            jobs = [("D1", mt5.TIMEFRAME_D1, 8000)]
            if s.name.upper() in H1_CORE:
                jobs.append(("H1", mt5.TIMEFRAME_H1, h1_bars))
            for tf, code, n in jobs:
                r = _rates(mt5, s.name, code, n)
                if r is None or len(r) < 500:
                    continue
                np.savez_compressed(out / f"{s.name}.{tf}.npz", t=r["time"], o=r["open"], h=r["high"], l=r["low"],
                                    c=r["close"], spread=r["spread"] * s.point)
            i = mt5.symbol_info(s.name)
            specs[s.name] = {"cls": cls, "path": s.path, "point": i.point, "contract": i.trade_contract_size,
                             "swap_mode": i.swap_mode, "swap_long": i.swap_long, "swap_short": i.swap_short,
                             "profit_ccy": i.currency_profit, "base_ccy": i.currency_base, "vol_min": i.volume_min,
                             "trade_mode": i.trade_mode}
            if not was_visible:
                mt5.symbol_select(s.name, False)
            print(f"{s.name:12s} {cls}", flush=True)
            spec_file.write_text(json.dumps(specs, indent=1))   # szimbólumonként ment, hogy félbeszakítható legyen
    finally:
        mt5.shutdown()


def import_csv(src: Path, out: Path) -> None:
    """A `trader backtest --mt5 --save-csv` által korábban mentett D1/ és H1/ mappák átvétele, MT5 nélkül."""
    from .data.csv_feed import load_csv

    out.mkdir(parents=True, exist_ok=True)
    specs: dict[str, dict] = {}
    for tf in ("D1", "H1"):
        sp_file = src / tf / "specs.json"
        old = json.loads(sp_file.read_text()) if sp_file.exists() else {}
        for f in sorted((src / tf).glob("*.csv")):
            bars = load_csv(f)
            sym = f.stem.upper()
            path = "Indexes" if sym in H1_CORE and not (len(sym) == 6 and sym[3:] in G10) else ""
            cls = classify(sym, path, -1 if path else 0)  # a JPN225 is hatbetűs, de nem deviza
            if cls is None or len(bars) < 500:
                continue
            np.savez_compressed(out / f"{sym}.{tf}.npz", t=np.array([int(b.time.timestamp()) for b in bars]),
                                o=[b.open for b in bars], h=[b.high for b in bars], l=[b.low for b in bars],
                                c=[b.close for b in bars], spread=[b.spread for b in bars])
            sp = old.get(sym, {})
            specs[sym] = {**sp, "cls": cls, "contract": sp.get("trade_contract_size")}
            print(f"{sym:12s} {tf} {cls} {len(bars)} gyertya", flush=True)
    (out / "specs.json").write_text(json.dumps(specs, indent=1))


# ------------------------------------------------------------------ adat
@dataclass
class Bars:
    sym: str
    cls: str
    t: np.ndarray
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray
    half: np.ndarray              # fél spread az ár arányában, a reális minimummal
    swap: tuple[float, float]     # (long, short) éjszakánként, a névérték arányában


def swap_fraction(sp: dict, price: float) -> tuple[float, float]:
    """MT5 swap módok: 0 = nincs, 1 = pont, 2 = a szimbólum alapdevizája/lot, 3 = letéti deviza/lot,
    4 = a számla devizája/lot, 5/6 = éves %. A 3-as és 4-es mód devizáját az instrumentum elszámoló
    devizájával közelítjük (CFD-nél ez a szokásos), mert a nagyságrend számít."""
    mode, lo, sh = sp.get("swap_mode"), sp.get("swap_long", 0.0), sp.get("swap_short", 0.0)
    contract = sp.get("contract")
    is_fx = str(sp.get("cls", "")).startswith("deviza")
    if mode == 1:
        k = sp["point"] / price
    elif mode in (2, 3) and contract and is_fx:
        k = 1 / contract                      # az alapdevizában a névérték = kontraktusméret
    elif mode in (2, 3, 4) and contract:
        k = 1 / (contract * price)
    elif mode in (5, 6):
        k = 1 / 100 / 360
    else:
        return 0.0, 0.0
    return lo * k, sh * k


def plausible_swap(sw: tuple[float, float]) -> tuple[float, float]:
    """Hibás swapadat ne termeljen ál-nyereséget: a hihetetlen jóváírás nulla, a hihetetlen levonás is korlátos."""
    def fix(x):
        y = x * 365
        return 0.0 if y > MAX_CARRY else -MAX_CARRY / 365 if y < -BAD_SWAP else x
    return fix(sw[0]), fix(sw[1])


def bad_bars(o, c, jump: float) -> np.ndarray:
    """Egyetlen hibás gyertya: a nyitó vagy a záró lehetetlenül messze van a szomszédos záróktól, amelyek
    viszont egymáshoz közel vannak. A valódi, megmaradó elmozdulás nem ilyen."""
    lo, lc = np.log(o), np.log(c)
    prev, nxt = np.r_[lc[0], lc[:-1]], np.r_[lc[1:], lc[-1]]
    off = lambda x: (np.abs(x - prev) > jump) & (np.abs(x - nxt) > jump)
    return (off(lo) | off(lc)) & (np.abs(nxt - prev) <= jump)


def usable_hours(sym: str, t: np.ndarray) -> np.ndarray:
    """Az "órás" adat egyes régi években napi egyetlen gyertya, néhány piacé pedig egy ideig elcsúszott: ezek kimaradnak."""
    _, inv, n = np.unique(t // DAY, return_inverse=True, return_counts=True)
    ok = n[inv] >= 5
    if sym in SHIFTED_BEFORE:
        ok &= t >= int(np.datetime64(SHIFTED_BEFORE[sym], "s").astype(np.int64))
    return ok


def _adjust_splits(o, h, l, c):
    ratios = [2, 3, 4, 5, 7, 10, 15, 20, 1.5]
    for i in np.flatnonzero(o[1:] / c[:-1] < 0.7) + 1:
        r = c[i - 1] / o[i]
        k = min(ratios, key=lambda x: abs(r / x - 1))
        if abs(r / k - 1) < 0.05:
            for x in (o, h, l, c):
                x[:i] /= k


def load(folder: Path, tf: str) -> tuple[list[Bars], list[str]]:
    specs = json.loads((folder / "specs.json").read_text())
    good, bad = [], []
    for sym, sp in specs.items():
        f = folder / f"{sym}.{tf}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        t, (o, h, l, c, spread) = z["t"].astype(np.int64), (z[k].astype(float).copy() for k in ("o", "h", "l", "c", "spread"))
        cls = sp["cls"]
        if cls == "reszveny":
            _adjust_splits(o, h, l, c)
        # nagy lyuk vagy lehetetlen ugrás két oldalát nem kötjük össze: a leghosszabb ép szakasz számít
        if tf != "D1":
            t, o, h, l, c, spread = (x[usable_hours(sym, t)] for x in (t, o, h, l, c, spread))
        jump = {"reszveny": 0.6, "nyersanyag": 0.5, "nemesfem": 0.35}.get(cls, 0.2)
        ok = ~bad_bars(o, c, jump)
        t, o, h, l, c, spread = (x[ok] for x in (t, o, h, l, c, spread))
        brk = np.flatnonzero((np.diff(t) > 15 * DAY) | (np.abs(np.diff(np.log(c))) > jump)) + 1
        edges = np.r_[0, brk, len(t)]
        k = int(np.argmax(np.diff(edges)))
        a, z_ = int(edges[k]), int(edges[k + 1])
        t, o, h, l, c, spread = (x[:z_] for x in (t, o, h, l, c, spread))
        need = 1500 if tf == "D1" else 8000
        flat = float(np.mean(h[a:] == l[a:])) if len(t) > a else 1.0
        if len(t) - a < need or flat > 0.05:
            bad.append(f"{sym} ({len(t) - a} jó gyertya, {flat:.0%} mozdulatlan)")
            continue
        t, o, h, l, c, spread = (x[a:] for x in (t, o, h, l, c, spread))
        floor = np.full(len(c), FLOOR_BP[cls] / 1e4)
        if tf != "D1":
            # napváltás körül (23-02 óra) a valódi spread kitágul, a gyertya viszont bid ár és a legkisebb spreadet
            # tárolja: e nélkül a hajnali long minden devizapárban ál-nyereséget mutat, az ellentétes párokban is
            floor[np.isin(t % DAY // 3600, (23, 0, 1))] *= ROLLOVER_X
        else:
            day_x, gap_x = OPEN_X_FX if cls.startswith("deviza") else OPEN_X
            floor *= np.where(np.diff(t, prepend=t[0]) > 1.5 * DAY, gap_x, day_x)
        half = np.maximum(spread / c, floor) / 2
        good.append(Bars(sym, cls, t, o, h, l, c, half, plausible_swap(swap_fraction(sp, c[-1]))))
    return good, bad


# ------------------------------------------------------------------ segédek
def sma(x, n):
    out = np.full(len(x), np.nan)
    if len(x) >= n:
        cs = np.cumsum(np.r_[0.0, x])
        out[n - 1:] = (cs[n:] - cs[:-n]) / n
    return out


def roll(x, n, fn):
    """Az előző n gyertya szélsője (a mostani nélkül)."""
    out = np.full(len(x), np.nan)
    if len(x) > n:
        out[n:] = fn(np.lib.stride_tricks.sliding_window_view(x, n)[:-1], axis=1)
    return out


def vol(c, n=60):
    r = np.diff(np.log(c), prepend=np.log(c[0]))
    v = sma(r * r, n) - sma(r, n) ** 2
    return np.sqrt(np.maximum(v, 1e-12))


def rsi2(c):
    d = np.diff(c, prepend=c[0])
    up, dn = np.zeros(len(c)), np.zeros(len(c))
    for i in range(1, len(c)):
        up[i] = (up[i - 1] + max(d[i], 0)) / 2
        dn[i] = (dn[i - 1] + max(-d[i], 0)) / 2
    return 100 * up / np.maximum(up + dn, 1e-12)


def nights(t):
    d = t // DAY
    return np.diff(d, append=d[-1])


def pnl(b: Bars, w: np.ndarray, swap: bool = True) -> np.ndarray:
    """w[t]: a t. záráskor eldöntött súly; a t+1. nyitástól a t+2. nyitásig él. Napi nettó hozam."""
    pos = np.r_[0.0, np.nan_to_num(w)[:-1]]
    r = np.r_[b.o[1:] / b.o[:-1] - 1, 0.0]
    cost = np.abs(np.diff(pos, prepend=0.0)) * b.half
    sw = np.where(pos > 0, pos * b.swap[0], -pos * b.swap[1]) * nights(b.t) if swap else 0.0
    return pos * r - cost + sw


def book(items: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """Egyenlő súlyú portfólió naponként; csak a már élő piacok számítanak a nevezőbe."""
    days = np.unique(np.concatenate([t // DAY for t, _ in items]))
    tot, live = np.zeros(len(days)), np.zeros(len(days))
    for t, r in items:
        d = t // DAY
        ix = np.searchsorted(days, d)
        np.add.at(tot, ix, r)
        live[ix[0]:ix[-1] + 1] += 1
    return days, tot / np.maximum(live, 1)


def stats(days, r) -> dict:
    """Mutatók 10%-os éves szórásra skálázva, hogy a módszerek összevethetők legyenek."""
    keep = np.cumsum(np.abs(r)) > 0
    days, r = days[keep], r[keep]
    if len(r) < 250 or r.std() == 0:
        return {}
    yrs = (days[-1] - days[0]) / 365.25
    ppy = len(r) / yrs
    sh = r.mean() / r.std() * np.sqrt(ppy)
    x = r * 0.10 / (r.std() * np.sqrt(ppy))
    eq = np.cumprod(1 + x)
    return {"evek": round(yrs, 1), "sharpe": round(float(sh), 2), "t": round(float(sh * np.sqrt(yrs)), 1),
            "hozam10": round(float(eq[-1] ** (1 / yrs) - 1) * 100, 1),
            "dd10": round(float(1 - (eq / np.maximum.accumulate(np.r_[1.0, eq])[1:]).min()) * 100, 1),
            "nyers_szoras": round(float(r.std() * np.sqrt(ppy)) * 100, 1)}


# ------------------------------------------------------------------ napi stratégiák (súly a záráskor)
def month_end(t):
    m = t.astype("datetime64[s]").astype("datetime64[M]")
    return np.r_[m[1:] != m[:-1], False]


def _hold_monthly(b, w):
    """Csak hónap végén igazít; két hónapvég között a súly állandó."""
    me = month_end(b.t)
    idx = np.where(me, np.arange(len(w)), -1)
    idx = np.maximum.accumulate(idx)
    return np.where(idx >= 0, np.nan_to_num(w)[np.maximum(idx, 0)], 0.0)


def risk(b):
    return np.minimum(0.10 / (vol(b.c) * np.sqrt(252)), 3.0)


def w_trend(b, side=0):
    s = np.zeros(len(b.c))
    for n in (21, 63, 252):
        s[252:] += np.sign(b.c[252:] / b.c[252 - n:len(b.c) - n] - 1) / 3
    if side:
        s = np.where(np.sign(s) == side, s, 0.0)
    return _hold_monthly(b, s * risk(b))


def w_hold(b):
    w = _hold_monthly(b, risk(b))
    w[:252] = 0
    return w


def w_ma200(b):
    up = np.where(b.c > sma(b.c, 200), 1.0, 0.0)
    return np.where(np.arange(len(up)) >= 252, _hold_monthly(b, up * risk(b)), 0.0)


def _stateful(enter, leave, size):
    w, pos = np.zeros(len(enter)), 0.0
    for i in range(252, len(enter)):
        if pos and leave[i]:
            pos = 0.0
        elif not pos and enter[i]:
            pos = size[i]
        w[i] = pos
    return w


def w_dip(b):
    r = rsi2(b.c)
    return _stateful((b.c > sma(b.c, 200)) & (r < 10), b.c > sma(b.c, 5), risk(b))


def w_rally_short(b):
    r = rsi2(b.c)
    return -_stateful((b.c < sma(b.c, 200)) & (r > 90), b.c < sma(b.c, 5), risk(b))


def w_turn_of_month(b):
    """Az utolsó kereskedési naptól az új hónap 3. napjáig. A hónapvég a naptárból előre ismert."""
    m = b.t.astype("datetime64[s]").astype("datetime64[M]").astype(np.int64)
    first = np.flatnonzero(np.diff(m)) + 1
    w = np.zeros(len(m))
    for f in first:
        w[max(f - 2, 0):f + 2] = 1.0      # döntés f-2 zárásakor -> pozíció az f-1. nyitástól az f+3. nyitásig
    w[:252] = 0
    return w * risk(b)


DAILY = {"sima tartás (long)": w_hold,
         "200 napos szűrő (long)": w_ma200,
         "trendkövetés 1/3/12 hó (long+short)": w_trend,
         "  ebből csak a long oldal": lambda b: w_trend(b, 1),
         "  ebből csak a short oldal": lambda b: w_trend(b, -1),
         "visszaesés vétele emelkedő trendben": w_dip,
         "felpattanás shortolása eső trendben": w_rally_short,
         "hónapforduló (long)": w_turn_of_month}


# ------------------------------------------------------------------ görbealakok
def shapes(b) -> dict[str, tuple[np.ndarray, int]]:
    c, m200, m20 = b.c, sma(b.c, 200), sma(b.c, 20)
    v = vol(b.c, 20)
    z = (c / m20 - 1) / (v * np.sqrt(10))
    hi55, lo55 = roll(b.h, 55, np.max), roll(b.l, 55, np.min)
    up, down = c > m200, c < m200
    vr = v / np.maximum(vol(b.c, 100), 1e-9)
    return {"emelkedő trend, új 55 napos csúcs -> vétel": (up & (c > hi55), 1),
            "emelkedő trend, visszahúzódás a 20 napos átlag alá -> vétel": (up & (z < -1), 1),
            "emelkedő trend, túlnyúlt (parabolikus) -> short": (up & (z > 2), -1),
            "emelkedő trend, túlnyúlt (parabolikus) -> vétel": (up & (z > 2), 1),
            "eső trend, új 55 napos mélypont -> short": (down & (c < lo55), -1),
            "eső trend, felpattanás a 20 napos átlag fölé -> short": (down & (z > 1), -1),
            "eső trend, zuhanó kés -> vétel": (down & (z < -2), 1),
            "nyugodt sáv után kitörés fel -> vétel": ((vr < 0.7) & (c > hi55), 1),
            "nyugodt sáv után kitörés le -> short": ((vr < 0.7) & (c < lo55), -1)}


def shape_study(bars, hold: int) -> list[dict]:
    """Az alakzat utáni `hold` napos, kockázathoz mért mozgás a piac saját átlagához képest."""
    acc: dict[str, list] = {}
    for b in bars:
        n = len(b.c)
        f = np.full(n, np.nan)
        f[:n - hold - 1] = b.o[hold + 1:] / b.o[1:n - hold] - 1
        s = vol(b.c) * np.sqrt(hold)
        cost = np.full(n, np.nan)
        cost[:n - hold - 1] = b.half[1:n - hold] + b.half[hold + 1:]      # belépő és kilépő nyitás spreadje
        z = f / s
        z[:252] = np.nan
        ok = np.isfinite(z)
        base = z[ok].mean()
        for name, (cond, d) in shapes(b).items():
            k = cond & ok
            acc.setdefault(name, []).append((b.t[k] // DAY, d * (z[k] - base), d * f[k] - cost[k]))
    out = []
    for name, parts in acc.items():
        day = np.concatenate([p[0] for p in parts])
        ex = np.concatenate([p[1] for p in parts])
        net = np.concatenate([p[2] for p in parts])
        if len(day) < 50:
            continue
        u, inv = np.unique(day, return_inverse=True)
        dm = np.bincount(inv, ex) / np.bincount(inv)
        eff = max(len(u) / hold, 2)       # átfedő ablakok: a független megfigyelések száma kisebb
        out.append({"alakzat": name, "eset": len(day), "tobblet_szoras": round(float(dm.mean()), 3),
                    "t": round(float(dm.mean() / dm.std() * np.sqrt(eff)), 1),
                    "nyero%": round(float((net > 0).mean() * 100)), "netto_bp": round(float(net.mean() * 1e4), 1)})
    return out


# ------------------------------------------------------------------ órás minták (szerveridő: 00:00 = New York-i zárás)
def trades(b: Bars, entries: list[tuple[int, int, int]]) -> list[tuple[int, float, float]]:
    """(jelzés gyertyája, irány, kilépő gyertya) -> (nap, bruttó bp, nettó bp); belépés a következő nyitón."""
    out = []
    for i, d, x in entries:
        x = min(x, len(b.c) - 1)
        if x <= i + 1:
            continue
        g = d * (b.o[x] / b.o[i + 1] - 1)
        nt = b.t[x] // DAY - b.t[i + 1] // DAY
        out.append((int(b.t[i] // DAY), g * 1e4, (g - b.half[i + 1] - b.half[x] + nt * b.swap[0 if d > 0 else 1]) * 1e4))
    return out


def summarize(tr) -> dict:
    if len(tr) < 40:
        return {}
    day, g, n = (np.array(x, float) for x in zip(*tr))
    u, inv = np.unique(day, return_inverse=True)
    dm = np.bincount(inv, n) / np.bincount(inv)
    half = np.median(u)
    return {"kotes": len(n), "brutto_bp": round(float(g.mean()), 2), "netto_bp": round(float(n.mean()), 2),
            "t_netto": round(float(dm.mean() / dm.std() * np.sqrt(len(u))), 1), "nyero%": round((n > 0).mean() * 100),
            "netto_1fele": round(float(n[day <= half].mean()), 2), "netto_2fele": round(float(n[day > half].mean()), 2)}


def _days(b):
    d = b.t // DAY
    st = np.flatnonzero(np.diff(d, prepend=d[0] - 1))
    return list(zip(st, np.r_[st[1:], len(d)]))


def e_sweep(b):
    """„Likviditás-söprés”: átszúrja a tegnapi szélsőt, de visszazár -> ellenkező irány, 8 óra."""
    out, ds = [], _days(b)
    for (pa, pe), (a, e) in zip(ds, ds[1:]):
        H, L = b.h[pa:pe].max(), b.l[pa:pe].min()
        for i in range(a, e):
            if b.h[i] > H and b.c[i] < H:
                out.append((i, -1, i + 9)); break
            if b.l[i] < L and b.c[i] > L:
                out.append((i, 1, i + 9)); break
    return out


def e_fvg(b):
    """Fair value gap: lendületes háromgyertyás rés, belépés az első visszatérésnél a rés irányába, 8 óra."""
    rng, out, n = sma(b.h - b.l, 24), {}, len(b.c)
    # minden rést külön követünk: ha egy rés sorsa döntené el, hogy egy másikat figyelünk-e, az a jövőbe látna
    for i in range(24, n):
        d = 1 if b.l[i] > b.h[i - 2] else -1 if b.h[i] < b.l[i - 2] else 0
        if not d or abs(b.c[i - 1] - b.o[i - 1]) <= rng[i - 2]:
            continue
        for j in range(i + 1, min(i + 25, n)):
            if (b.l[j] <= b.l[i]) if d > 0 else (b.h[j] >= b.h[i]):
                if b.c[j] > b.h[i - 2] if d > 0 else b.c[j] < b.l[i - 2]:
                    out.setdefault(j, (j, d, j + 9))
                break
    return [out[j] for j in sorted(out)]


def e_range_break(b):
    """Az ázsiai sáv (00–08) kitörése londoni nyitás után (09–12), tartás 20 óráig."""
    hr, out = b.t % DAY // 3600, []
    for a, e in _days(b):
        asia = np.flatnonzero(hr[a:e] < 8) + a
        if len(asia) < 5:
            continue
        H, L = b.h[asia].max(), b.l[asia].min()
        ends = np.flatnonzero(hr[a:e] >= 20) + a
        for i in np.flatnonzero((hr[a:e] >= 9) & (hr[a:e] < 12)) + a:
            d = 1 if b.c[i] > H else -1 if b.c[i] < L else 0
            if d:
                if len(ends):
                    out.append((i, d, ends[0]))
                break
    return out


def e_window(b, start, end):
    """Minden nap long a `start` órától az `end` óráig (átnyúlhat éjfélen)."""
    hr = b.t % DAY // 3600
    ent, exi = np.flatnonzero(hr == start), np.flatnonzero(hr == end)
    out = []
    for i in ent:
        k = np.searchsorted(exi, i + 1)
        if k < len(exi) and b.t[exi[k]] - b.t[i] < 4 * DAY and i > 0:
            out.append((i - 1, 1, exi[k]))
    return out


def nfp_days(b):
    """Hónapok első péntekje: az amerikai munkaerőpiaci jelentés (NFP) szokásos napja (közelítés)."""
    d = b.t // DAY
    dom = (b.t.astype("datetime64[s]").astype("datetime64[D]") - b.t.astype("datetime64[s]").astype("datetime64[M]")).astype(int)
    return (d + 3) % 7 == 4, dom < 7


def nfp(b) -> dict:
    fri, first = nfp_days(b)
    hr = b.t % DAY // 3600
    mv = np.abs(b.c / b.o - 1) * 1e4
    prof = {int(h): float(mv[fri & first & (hr == h)].mean() / max(mv[fri & ~first & (hr == h)].mean(), 1e-9))
            for h in range(10, 20) if (fri & first & (hr == h)).sum() > 10}
    if not prof:
        return {}
    H = max(prof, key=prof.get)
    ent = [(i, int(np.sign(b.c[i] - b.o[i])), i + 5) for i in np.flatnonzero(fri & first & (hr == H)) if b.c[i] != b.o[i]]
    return {"hir_oraja": H, "hanyszoros_mozgas": round(prof[H], 1),
            "atlag_mozgas_bp": round(float(mv[fri & first & (hr == H)].mean()), 1), **summarize(trades(b, ent))}


def hour_profile(b) -> dict:
    hr = b.t % DAY // 3600
    r = (np.r_[b.o[1:], b.c[-1]] / b.o - 1) * 1e4
    sess = {"Ázsia 01-09": (1, 9), "London 09-15": (9, 15), "New York 15-23": (15, 23)}
    yrs = (b.t[-1] - b.t[0]) / DAY / 365.25
    out = {}
    for k, (a, e) in sess.items():
        x = r[(hr >= a) & (hr < e)]
        out[k] = {"evi%": round(float(x.sum() / yrs / 100), 1), "t": round(float(x.mean() / x.std() * np.sqrt(len(x))), 1)}
    return out


HOURLY = {"likviditás-söprés (smart money)": e_sweep, "fair value gap (smart money)": e_fvg,
          "ázsiai sáv kitörése": e_range_break,
          "csak éjszaka long (23->09)": lambda b: e_window(b, 23, 9),
          "csak Ázsia long, swap nélkül (01->09)": lambda b: e_window(b, 1, 9),
          "csak New York short (15->22)": lambda b: [(i, -1, x) for i, _, x in e_window(b, 15, 22)]}


# ------------------------------------------------------------------ futtatás
def run(folder: Path) -> dict:
    d1, bad = load(folder, "D1")
    h1, bad1 = load(folder, "H1")
    res: dict = {"D1": {}, "gorbek": {}, "H1": {}, "nfp": {}, "orak": {}, "swap_eves%": {}}
    lines: list[str] = []

    def say(x=""):
        lines.append(x)
        print(x, flush=True)

    classes = sorted({b.cls for b in d1})
    for k in classes:
        g = [b for b in d1 if b.cls == k]
        say(f"{k}: {len(g)} piac, {min(b.t[0] for b in g).astype('datetime64[s]').astype('datetime64[D]')}-tól: "
            + " ".join(b.sym for b in g))
    say(f"Kihagyva (hibás/kevés adat): {', '.join(bad + bad1) or 'nincs'}")

    specs = json.loads((folder / "specs.json").read_text())
    closed = [b.sym for b in d1 if specs[b.sym].get("trade_mode", 4) != 4]
    say(f"Most nem (vagy csak korlátozottan) kereskedhető ezen a számlán: {', '.join(closed) or 'nincs'}")

    groups = {k: [b for b in d1 if b.cls == k] for k in classes}
    groups["MIND, egzotikus deviza és részvény nélkül"] = [b for b in d1 if b.cls not in ("deviza-egzotikus", "reszveny")]
    books = {}
    for gname, g in groups.items():
        say(f"\n=== NAPI, {gname} ({len(g)} piac) | 10%-os éves szórásra skálázva ===")
        res["D1"][gname] = {}
        for sname, fn in DAILY.items():
            days, r = book([(b.t, pnl(b, fn(b))) for b in g])
            _, r0 = book([(b.t, pnl(b, fn(b), swap=False)) for b in g])
            books[gname, sname] = (days, r)
            mid = days[np.searchsorted(np.cumsum(np.abs(r)), np.abs(r).sum() / 2)] if r.any() else days[0]
            s, sa, sb, s0 = stats(days, r), stats(days[days <= mid], r[days <= mid]), stats(days[days > mid], r[days > mid]), stats(days, r0)
            if not s:
                continue
            s.update(sharpe_1fele=sa.get("sharpe"), sharpe_2fele=sb.get("sharpe"), sharpe_swap_nelkul=s0.get("sharpe"))
            res["D1"][gname][sname] = s
            say(f"{sname:38s} Sharpe {s['sharpe']:5.2f} (t {s['t']:4.1f}; felek {s['sharpe_1fele']} / {s['sharpe_2fele']}; "
                f"swap nélkül {s['sharpe_swap_nelkul']}) hozam {s['hozam10']:5.1f}%/év, DD {s['dd10']:4.1f}%, {s['evek']} év")

    for gname, g in groups.items():
        for hold in (5, 20):
            rows = shape_study(g, hold)
            res["gorbek"][f"{gname} {hold} nap"] = rows
            say(f"\n=== GÖRBEALAKOK, {gname}, {hold} nap múlva ===")
            for x in rows:
                say(f"{x['alakzat']:62s} {x['eset']:6d} eset | többlet {x['tobblet_szoras']:+.3f} szórás (t {x['t']:4.1f}) | "
                    f"nyerő {x['nyero%']}% | nettó {x['netto_bp']:+.1f} bp")

    for sname, fn in HOURLY.items():
        say(f"\n=== ÓRÁS, {sname} | bp kötésenként ===")
        res["H1"][sname], per = {}, {}
        for b in h1:
            tr = trades(b, fn(b))
            per.setdefault(b.cls, []).extend(tr)
            per.setdefault("mind", []).extend(tr)
            res["H1"][sname][b.sym] = s = summarize(tr)
            if s:
                say(f"  {b.sym:9s} {s}")
        for k, tr in per.items():
            res["H1"][sname][k] = s = summarize(tr)
            say(f"  [{k}] {s}")

    say("\n=== NFP (hónap első péntekje): a hír órájának mozgása és folytatódása 4 óráig ===")
    for b in h1:
        res["nfp"][b.sym] = nfp(b)
        say(f"  {b.sym:9s} {res['nfp'][b.sym]}")
    say("\n=== MELYIK NAPSZAKBAN KELETKEZIK A HOZAM (költség nélkül) ===")
    for b in h1:
        res["orak"][b.sym] = hour_profile(b)
        say(f"  {b.sym:9s} {res['orak'][b.sym]}")
    say("\n=== MAI SWAP, ÉVES % (long / short) – ennyit fizetsz (-) vagy kapsz (+) a tartásért ===")
    for b in d1:
        res["swap_eves%"][b.sym] = [round(x * 365 * 100, 1) for x in b.swap]
    say("  " + "; ".join(f"{k} {v[0]}/{v[1]}" for k, v in res["swap_eves%"].items()))
    (folder / "eredmeny.txt").write_text("\n".join(lines), encoding="utf-8")
    (folder / "eredmeny.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trader.piacteszt", description=__doc__.split("\n")[0])
    ap.add_argument("mit", choices=["letolt", "atvesz", "teszt"])
    ap.add_argument("mappa", type=Path)
    ap.add_argument("--honnan", type=Path, default=Path("adat"), help="atvesz: a korábbi CSV-k mappája (benne D1, H1)")
    ap.add_argument("--h1-bars", type=int, default=50_000)
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if a.mit == "letolt":
        download(a.mappa, a.h1_bars)
    elif a.mit == "atvesz":
        import_csv(a.honnan, a.mappa)
    else:
        run(a.mappa)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
