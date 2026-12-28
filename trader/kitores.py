"""Két közzétett napközbeni szabály ellenőrzése amerikai részvényeken, a szerzők eredeti beállításaival.

    python -m trader.kitores letolt adat\\reszveny_m5       # 5 perces gyertyák az MT5-ből (csak olvas), folytatható
    python -m trader.kitores teszt adat\\reszveny_m5        # kitores.txt és .json ugyanoda
    python -m trader.kitores letolt1 adat\\reszveny_m1      # 1 perces gyertyák, az utolsó kb. egy év
    python -m trader.kitores teszt1 adat\\reszveny_m1       # csak a nyitó kitörés, pontos belépési sorrenddel

1. Nyitó kitörés a nap felkapott részvényein (Zarattini–Barbon–Aziz, 2024. február): az első 5 perc forgalma az előző
   14 nap ugyanezen átlagához képest; a TOP legnagyobb, ha legalább 1; ár > 5 $, ATR(14) > 0,5 $. Ha az első gyertya
   emelkedett, vételi stop a csúcsán, ha esett, eladási stop az alján; stop az ATR 10%-ára; zárás a nap végén.
2. Napközbeni trend (Zarattini–Aziz–Barbon, 2024. május) SPY-on és QQQ-n: félóránként vétel, ha az ár a szokásos napközbeni
   mozgás sávja és a VWAP fölött van, shortolás tükörképben; kilépés, ha visszaér; zárás a nap végén.
Előre rögzített feltétel: a szabály akkor megy tovább, ha a közzététel ELŐTT és UTÁN is pluszos költség után, és a
közzététel utáni, naponként számolt t legalább 2. Nincs beállításkeresés. A részvénylista mai, ezért a múltban
kissé szépít. Ha a belépés és a stop ugyanabba a gyertyába esik, a "rossz" változat stopnak veszi, a "jó" csak akkor,
ha a gyertya a stopon túl zárt. Véletlen árakon 5 perces gyertyával a "rossz" kötésenként kb. −14 bp, a "jó" +13 bp, tehát
abból a kérdés nem dönthető el; ezért kell az 1 perces mérés, ahol a két változat közel van. Ott (egy év, mind a közzététel
után, 5 bp költséggel): átmegy, ha a "rossz" pluszos és t >= 2; megbukik, ha a "jó" t-je 2 alatt van; különben eldöntetlen."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

DAY = 86400
TOP, STOP_ATR, MAX_LEVER = 10, 0.10, 4.0
PUBLISHED = {"kitores": "2024-02-16", "sav": "2024-05-10"}
COSTS = (0, 2, 5, 10)                          # oda-vissza, bp
TICKERS = """SPY QQQ AAPL MSFT NVDA AMZN GOOGL META TSLA AVGO COST NFLX AMD INTC MU QCOM TXN AMAT LRCX KLAC MRVL ADBE CRM ORCL CSCO
PYPL SHOP SQ COIN MSTR MARA RIOT PLTR SOFI HOOD UBER LYFT ABNB DASH RBLX SNAP PINS ROKU ZM DOCU TWLO NET DDOG SNOW CRWD ZS OKTA PANW FTNT
MDB TEAM WDAY NOW INTU ISRG REGN VRTX GILD AMGN BIIB MRNA BNTX PFE MRK LLY JNJ ABBV BMY UNH CVS WBA BA CAT DE GE HON LMT RTX F GM RIVN LCID NIO
XPEV LI BABA JD PDD BIDU TSM ASML ARM SMCI DELL HPQ IBM JPM BAC C WFC GS MS SCHW AXP V MA BLK XOM CVX OXY COP SLB HAL DVN FCX NEM CLF X AA
WMT TGT HD LOW NKE SBUX MCD CMG DIS CMCSA T VZ TMUS KO PEP PG KHC AAL DAL UAL LUV CCL RCL NCLH MGM WYNN LVS DKNG EBAY ETSY CHWY W GME AMC
ENPH FSLR SEDG RUN PLUG UPST AFRM CVNA CAVA ON WDC STX""".split()


def download(out: Path, bars: int = 99_000, minute: bool = False) -> None:
    import MetaTrader5 as mt5

    from .piacteszt import _rates

    if not mt5.initialize():
        raise SystemExit(f"MT5 inicializálás sikertelen: {mt5.last_error()}")
    try:
        out.mkdir(parents=True, exist_ok=True)
        for s in TICKERS:
            f = out / f"{s}.npz"
            i = mt5.symbol_info(s)
            if f.exists() or i is None:
                print(s, "megvan" if f.exists() else "nincs ilyen", flush=True)
                continue
            shown = i.visible
            if not shown and not mt5.symbol_select(s, True):
                continue
            r = _rates(mt5, s, mt5.TIMEFRAME_M1 if minute else mt5.TIMEFRAME_M5, bars)
            if r is not None and len(r) > 5000:
                np.savez_compressed(f, t=r["time"], **{k: r[n].astype("f4") for k, n in zip("ohlc", ("open", "high", "low", "close"))},
                                    v=np.where(r["real_volume"].sum() > 0, r["real_volume"], r["tick_volume"]).astype("f4"),
                                    spread=(r["spread"] * i.point).astype("f4"), valodi_forgalom=bool(r["real_volume"].sum() > 0))
            print(s, 0 if r is None else len(r), flush=True)
            if not shown:
                mt5.symbol_select(s, False)
    finally:
        mt5.shutdown()


def grid(z, step: int = 300) -> dict[str, np.ndarray]:
    """Napok × `step` másodperces rekeszek (9:30–16:00 New York; a szerveridő New York + 7 óra). Hiányzó rekesz: nan.

    Az óraátállítások közti hetekben a különbség csak 6 óra: ilyenkor a nap első gyertyája 8:30-ra esik, ezt toljuk vissza."""
    ny = np.asarray(z["t"], np.int64) - 7 * 3600
    _, first, inv = np.unique(ny // DAY, return_index=True, return_inverse=True)
    ny = ny + np.where(np.abs(ny[first] % DAY - 30600) < 600, 3600, 0)[inv]
    n = 23400 // step
    slot = (ny % DAY - 34200) // step
    ok = (slot >= 0) & (slot < n)
    days, inv = np.unique(ny[ok] // DAY, return_inverse=True)
    g = {"day": days}
    for k in "ohlcv":
        g[k] = np.full((len(days), n), np.nan)
        g[k][inv, slot[ok]] = np.asarray(z[k], float)[ok]
    full = (np.isfinite(g["c"]).sum(1) >= 0.77 * n) & np.isfinite(g["c"][:, 0])       # rövidített és hiányos napok nélkül
    return {k: v[full] for k, v in g.items()}


def prev_mean(x: np.ndarray, n: int = 14) -> np.ndarray:
    """Az előző n nap átlaga, a mai nap nélkül."""
    out = np.full(x.shape, np.nan)
    for i in range(n, len(x)):
        out[i] = x[i - n:i].mean(0)
    return out


def orb(g: dict) -> dict[str, np.ndarray]:
    """Naponta egy részvény: relatív forgalom, irány, és a hozam a névértékre, jó és rossz változatban."""
    m = g["c"].shape[1] // 78                                     # ennyi gyertya az első 5 perc
    hi, lo = np.nanmax(g["h"], 1), np.nanmin(g["l"], 1)
    close = np.array([r[np.isfinite(r)][-1] for r in g["c"]])
    pc = np.r_[np.nan, close[:-1]]
    tr = np.fmax(hi - lo, np.fmax(np.abs(hi - pc), np.abs(lo - pc)))
    atr = prev_mean(tr)
    vol = np.nansum(g["v"][:, :m], 1)
    rel = vol / prev_mean(vol)
    top, low = np.nanmax(g["h"][:, :m], 1), np.nanmin(g["l"][:, :m], 1)
    five = np.array([x[np.isfinite(x)][-1] for x in g["c"][:, :m]])
    side = np.sign(five - g["o"][:, 0])
    split = np.abs(g["o"][:, 0] / pc - 1) > 0.4                  # részvényosztás vagy hibás ár
    use = np.isfinite(atr) & np.isfinite(rel) & (g["o"][:, 0] > 5) & (atr > 0.5) & (side != 0) & ~split
    bad, good, risk = (np.full(len(hi), np.nan) for _ in range(3))
    for i in np.flatnonzero(use):
        s = side[i]
        ok = np.isfinite(g["c"][i, m:])
        o, h, l, c = (s * g[k][i, m:][ok] for k in "ohlc")
        if s < 0:
            h, l = l, h
        level = s * (top if s > 0 else low)[i]
        hit = np.flatnonzero(h >= level)
        if not len(hit):
            continue
        e = hit[0]
        entry = max(level, o[e])
        stop = entry - STOP_ATR * atr[i]
        after = np.flatnonzero(l[e + 1:] <= stop)
        later = min(stop, o[e + 1 + after[0]]) if len(after) else c[-1]
        bad[i] = ((stop if l[e] <= stop else later) - entry) / abs(entry)
        good[i] = ((stop if c[e] <= stop else later) - entry) / abs(entry)
        risk[i] = STOP_ATR * atr[i] / abs(entry)
    return {"day": g["day"], "rel": np.where(use, rel, np.nan), "bad": bad, "good": good, "risk": risk}


def portfolio(stocks: dict[str, dict], key: str, cost_bp: float, random: bool = False) -> tuple[np.ndarray, np.ndarray, int]:
    """Napi hozam a számlára: 1% kockázat helyenként a TOP helyből, összesen legfeljebb 4× kötésérték."""
    rows = [(d, r, x, k) for s in stocks.values() for d, r, x, k in zip(s["day"], s["rel"], s[key], s["risk"]) if r > (0 if random else 1)]
    by: dict[int, list] = {}
    for d, r, x, k in rows:
        by.setdefault(int(d), []).append((r, x, k))
    rng = np.random.default_rng(0)
    days, out, n = sorted(by), [], 0
    for d in days:
        pick = sorted(by[d], key=lambda a: -a[0])[:TOP] if not random else [by[d][j] for j in rng.permutation(len(by[d]))[:TOP]]
        tot = 0.0
        for _, x, k in pick:
            if np.isfinite(x):
                size = min(0.01 / k, MAX_LEVER) / TOP
                tot += size * (x - cost_bp / 1e4)
                n += 1
        out.append(tot)
    return np.array(days), np.array(out), n


def band(g: dict, cost_bp: float) -> tuple[np.ndarray, np.ndarray, int]:
    """Napközbeni trend egy piacon, 1× kötésértékkel."""
    c, o0 = g["c"].copy(), g["o"][:, 0]
    for j in range(1, 78):
        c[:, j] = np.where(np.isfinite(c[:, j]), c[:, j], c[:, j - 1])
    sigma = prev_mean(np.abs(c / o0[:, None] - 1))
    pc = np.r_[np.nan, c[:-1, -1]]
    typ = (np.nan_to_num(g["h"]) + np.nan_to_num(g["l"]) + np.nan_to_num(g["c"])) / 3
    v = np.nan_to_num(g["v"]) * np.isfinite(g["c"])
    vwap = np.cumsum(typ * v, 1) / np.maximum(np.cumsum(v, 1), 1e-9)
    up = np.fmax(o0, pc)[:, None] * (1 + sigma)
    dn = np.fmin(o0, pc)[:, None] * (1 - sigma)
    ok = np.isfinite(sigma[:, 0]) & np.isfinite(pc) & (np.abs(o0 / pc - 1) < 0.2)
    ret, n = np.zeros(len(c)), 0
    for i in np.flatnonzero(ok):
        pos, px = 0, 0.0
        for j in range(5, 77, 6):                               # 10:00, 10:30, ... : a gyertya zárása
            p = c[i, j]
            hi, lo = max(up[i, j], vwap[i, j]), min(dn[i, j], vwap[i, j])
            new = 1 if p > hi else -1 if p < lo else 0
            if new != pos:
                q = g["o"][i, j + 1] if np.isfinite(g["o"][i, j + 1]) else p
                if pos:
                    ret[i] += pos * (q / px - 1) - cost_bp / 1e4
                if new:
                    n += 1
                pos, px = new, q
        if pos:
            ret[i] += pos * (c[i, -1] / px - 1) - cost_bp / 1e4
    return g["day"][ok], ret[ok], n


def stat(day: np.ndarray, r: np.ndarray, since: str | None, until: str | None) -> dict:
    a = -10 ** 9 if since is None else np.datetime64(since, "D").astype(int)
    z = 10 ** 9 if until is None else np.datetime64(until, "D").astype(int)
    x = r[(day >= a) & (day < z)]
    if len(x) < 60 or x.std() == 0:
        return {"nap": len(x)}
    eq = np.cumsum(x)
    return {"nap": len(x), "ev%": round(25200 * x.mean(), 1), "sharpe": round(float(x.mean() / x.std() * 252 ** 0.5), 2),
            "t": round(float(x.mean() / x.std() * len(x) ** 0.5), 1), "visszaeses%": round(100 * float((np.maximum.accumulate(eq) - eq).max()), 1)}


def run(data: dict[str, dict], only_orb: bool = False) -> tuple[str, dict]:
    L, js = [], {}
    stocks = {s: orb(g) for s, g in data.items() if s not in ("SPY", "QQQ")}

    def add(name: str, pub: str, f) -> None:
        for c in COSTS:
            d, r, n = f(c)
            js[f"{name} | {c} bp"] = {"kotes": n, "elotte": stat(d, r, None, pub), "utana": stat(d, r, pub, None)}
            L.append(f"{name} | költség {c} bp | {n} kötés | közzététel előtt {js[f'{name} | {c} bp']['elotte']} | utána {js[f'{name} | {c} bp']['utana']}")
    for key, name in (("bad", "nyitó kitörés, rossz változat"), ("good", "nyitó kitörés, jó változat")):
        add(name, PUBLISHED["kitores"], lambda c: portfolio(stocks, key, c))
    add("nyitó kitörés, véletlen részvények (rossz változat)", PUBLISHED["kitores"], lambda c: portfolio(stocks, "bad", c, random=True))
    for s in ("SPY", "QQQ"):
        if s in data and not only_orb:
            add(f"napközbeni trend, {s}", PUBLISHED["sav"], lambda c: band(data[s], c))
    return "\n".join(L), js


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cmd, folder = sys.argv[1], Path(sys.argv[2])
    minute = cmd.endswith("1")
    if cmd.startswith("letolt"):
        return download(folder, minute=minute)
    data, real, sp = {}, 0, []
    for f in sorted(folder.glob("*.npz")):
        z = np.load(f)
        g = grid(z, 60 if minute else 300)
        if len(g["day"]) > 100:
            data[f.stem] = g
            real += bool(z["valodi_forgalom"])
            sp.append(1e4 * float(np.median(z["spread"] / z["c"])))
    span = [np.datetime64(int(f(g["day"][k] for g in data.values())), "D") for f, k in ((min, 0), (max, -1))]
    txt, js = run(data, only_orb=minute)
    txt = (f"{len(data)} részvény, {span[0]} – {span[1]}, valódi forgalmi adat: {real}, a gyertyák spreadje jellemzően {np.median(sp):.1f} bp\n" + txt)
    print(txt)
    (folder / "kitores.txt").write_text(txt, encoding="utf-8")
    (folder / "kitores.json").write_text(json.dumps(js, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
