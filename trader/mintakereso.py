"""Mintakereső: mi után szokott emelkedni vagy esni az ár, és melyik piac követi a másikat?

    python -m trader.mintakereso adat\\piac          # kimenet: mintak.txt, mintak.json

Több ezer mintát próbál ki, ezért a véletlen is adna „nyerőket”. A védekezés:
1. KERESÉS az idősor első 60%-án, a sok próbálkozásra szigorított küszöbbel (Benjamini–Hochberg, 10%);
2. MEGERŐSÍTÉS a következő 20%-on: ugyanaz az irány, p < 5%;
3. ZÁRÓVIZSGA az utolsó 20%-on, amelyet a keresés sosem látott; itt a költség utáni eredmény is számít;
4. KONTROLL: ugyanez a keresés eltolt idősorokon, ahol biztosan nincs kapcsolat. Ha ott is ennyi minta
   „nyer”, a talált minták értéktelenek.
A hatás mindig a piac saját átlagához mért többlet, így az általános emelkedés nem számít mintának.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from .piacteszt import DAY, Bars, load, nights, roll, rsi2, sma, vol

HORIZONS = {"D1": (1, 5, 20), "H1": (1, 4, 24)}
BLOCK = {"D1": 20, "H1": 120}        # ennyi időpont egy független tömb (az átfedő és együtt mozgó esetek miatt)
CUTS = (0.6, 0.8)
MIN_CASES, MIN_BLOCKS = 150, 25


# ------------------------------------------------------------------ feltételek (csak a záráskor ismert adatból)
def _streak(c, up):
    d = np.diff(c, prepend=c[0])
    hit, out = (d > 0) if up else (d < 0), np.zeros(len(c), int)
    for i in range(1, len(c)):
        out[i] = out[i - 1] + 1 if hit[i] else 0
    return out


def conditions(b: Bars, tf: str) -> dict[str, np.ndarray]:
    c, n = b.c, len(b.c)
    v = vol(c, 60)

    def z(k):
        out = np.full(n, np.nan)
        out[k:] = np.log(c[k:] / c[:-k]) / (v[k:] * math.sqrt(k))
        return out

    u = "nap" if tf == "D1" else "óra"
    z1, z5, z20, z60, z250 = (z(k) for k in (1, 5, 20, 60, 250))
    m50, m200, r2 = sma(c, 50), sma(c, 200), rsi2(c)
    vr = vol(c, 10) / v
    rng = np.maximum(b.h - b.l, 1e-12)
    loc = (c - b.l) / rng
    ph, pl = np.r_[np.nan, b.h[:-1]], np.r_[np.nan, b.l[:-1]]
    out = {
        f"nagy esés 1 {u} alatt": z1 < -1.5, f"nagy emelkedés 1 {u} alatt": z1 > 1.5,
        f"nagy esés 5 {u} alatt": z5 < -1.5, f"nagy emelkedés 5 {u} alatt": z5 > 1.5,
        f"esés 20 {u} alatt": z20 < -1, f"emelkedés 20 {u} alatt": z20 > 1,
        f"esés 60 {u} alatt": z60 < -0.5, f"emelkedés 60 {u} alatt": z60 > 0.5,
        f"esés 250 {u} alatt": z250 < -0.5, f"emelkedés 250 {u} alatt": z250 > 0.5,
        f"a 200-as átlag fölött": c > m200, f"a 200-as átlag alatt": c < m200,
        f"az 50-es átlag fölött": c > m50, f"az 50-es átlag alatt": c < m50,
        f"új 250-es csúcs": c > roll(b.h, 250, np.max), f"új 250-es mélypont": c < roll(b.l, 250, np.min),
        "túladott (RSI2 < 10)": r2 < 10, "túlvett (RSI2 > 90)": r2 > 90,
        "nyugodt piac": vr < 0.6, "vad piac": vr > 1.5,
        "3 vagy több eső gyertya": _streak(c, False) >= 3, "3 vagy több emelkedő gyertya": _streak(c, True) >= 3,
        "a gyertya alján zárt": loc < 0.15, "a gyertya tetején zárt": loc > 0.85,
        "belső gyertya": (b.h < ph) & (b.l > pl), "külső gyertya": (b.h > ph) & (b.l < pl),
        "átszúrta az előző mélypontot, de visszazárt": (b.l < pl) & (c > pl),
        "átszúrta az előző csúcsot, de visszazárt": (b.h > ph) & (c < ph),
    }
    if tf == "D1":
        dow = (b.t // DAY + 3) % 7
        dom = (b.t.astype("datetime64[s]").astype("datetime64[D]")
               - b.t.astype("datetime64[s]").astype("datetime64[M]")).astype(int) + 1
        for i, name in enumerate(("hétfő", "kedd", "szerda", "csütörtök", "péntek")):
            out[f"{name} zárása után"] = dow == i
        out["hónap vége (27-től)"], out["hónap eleje (1-3.)"] = dom >= 27, dom <= 3
    else:
        hr = b.t % DAY // 3600
        out["ázsiai órák"], out["londoni délelőtt"] = (hr >= 2) & (hr < 9), (hr >= 9) & (hr < 15)
        out["New York-i órák"] = (hr >= 15) & (hr < 22)
    return {k: np.asarray(x, bool) for k, x in out.items()}


# ------------------------------------------------------------------ panel: sorok = időpontok, oszlopok = piacok
class Panel:
    def __init__(self, bars: list[Bars], tf: str, horizons):
        self.bars, self.tf = bars, tf
        key = (lambda b: b.t // DAY) if tf == "D1" else (lambda b: b.t // 3600)
        self.times = np.unique(np.concatenate([key(b) for b in bars]))
        T, M = len(self.times), len(bars)
        conds = [conditions(b, tf) for b in bars]
        self.names = list(conds[0])
        self.C = np.zeros((T, M, len(self.names)), np.float32)
        self.Y = {h: np.full((T, M), np.nan) for h in horizons}      # kockázathoz mért jövőbeli mozgás
        self.D = {h: np.full((T, M), np.nan) for h in horizons}      # ugyanaz egy gyertyával később belépve
        self.R = {h: np.full((T, M), np.nan) for h in horizons}      # nyers hozam
        self.cost = {h: np.full((T, M, 2), np.nan) for h in horizons}  # long és short teljes költsége
        self.Z = {k: np.full((T, M), np.nan) for k in (1, 5, 20)}    # múltbeli mozgás a vezető piacokhoz
        self.last = {}
        for j, b in enumerate(bars):
            ix, n = np.searchsorted(self.times, key(b)), len(b.c)
            v = vol(b.c, 60)
            for k, name in enumerate(self.names):
                x = conds[j][name].copy()
                x[:260] = False
                self.C[ix, j, k] = x
            self.last[b.sym] = [nm for nm in self.names if conds[j][nm][-1]]
            cn = np.r_[0, np.cumsum(nights(b.t))]
            for h in horizons:
                e = np.arange(260, n - h - 2)
                x = e + 1 + h
                raw = b.o[x] / b.o[e + 1] - 1
                sc = v[e] * math.sqrt(h)
                self.R[h][ix[e], j] = raw
                self.Y[h][ix[e], j] = np.clip(raw / sc, -5, 5)
                self.D[h][ix[e], j] = np.clip((b.o[x + 1] / b.o[e + 2] - 1) / sc, -5, 5)
                nt, sp = cn[x] - cn[e + 1], b.half[e + 1] + b.half[x]
                self.cost[h][ix[e], j, 0] = sp - nt * b.swap[0]
                self.cost[h][ix[e], j, 1] = sp - nt * b.swap[1]
            for k in self.Z:
                z = np.log(b.c[k:] / b.c[:-k]) / (v[k:] * math.sqrt(k))
                z[:max(260 - k, 0)] = np.nan
                self.Z[k][ix[k:], j] = np.clip(z, -3, 3)
        cells = np.cumsum(np.isfinite(self.Y[horizons[0]]).sum(axis=1))
        self.cut = [int(np.searchsorted(cells, q * cells[-1])) for q in CUTS]

    def segments(self, h):
        """Három időszakasz, köztük h+2 gyertya szünettel, hogy a jövőbeli mozgás ne lógjon át."""
        a, b = self.cut
        g = h + 2
        return [slice(0, a - g), slice(a, b - g), slice(b, len(self.times))]

    def dates(self):
        f = DAY if self.tf == "D1" else 3600
        return [str(np.datetime64(int(self.times[i]) * f, "s"))[:10] for i in (0, *self.cut, -1)]


def _demean(y):
    m = np.isfinite(y)
    n = m.sum(axis=0)
    mean = np.where(n > 0, np.nansum(y, axis=0) / np.maximum(n, 1), 0.0)
    return y - mean


def block_t(S, N, block_axis=0):
    """Tömbönkénti összegekből átlag és tömbökre robusztus t-érték."""
    s, n = S.sum(block_axis), N.sum(block_axis)
    m = s / np.maximum(n, 1)
    var = (S * S).sum(block_axis) - 2 * m * (S * N).sum(block_axis) + m * m * (N * N).sum(block_axis)
    k = (N > 0).sum(block_axis)
    se = np.sqrt(np.maximum(var, 1e-12) * k / np.maximum(k - 1, 1)) / np.maximum(n, 1)
    t = np.where((n >= MIN_CASES) & (k >= MIN_BLOCKS), m / np.maximum(se, 1e-12), 0.0)
    return m, t, n, k


def pair_stats(C, Y, block):
    """Minden feltétel és feltételpár egyszerre: a K×K mátrix [i, j] eleme az „i ÉS j” minta."""
    K = C.shape[2]
    S, N = [], []
    for a in range(0, len(Y), block):
        y = Y[a:a + block].ravel()
        ok = np.isfinite(y)
        if not ok.any():
            continue
        X = C[a:a + block].reshape(-1, K)[ok]
        S.append(X.T @ (X * y[ok, None].astype(np.float32)))
        N.append(X.T @ X)
    if not S:
        z = np.zeros((K, K))
        return z, z, z, z
    return block_t(np.array(S, float), np.array(N, float))


def pval(t):
    return np.vectorize(lambda x: math.erfc(abs(x) / math.sqrt(2)))(t)


def bh(p, q=0.10):
    """Benjamini–Hochberg: ennyi lehet a legnagyobb elfogadható p-érték."""
    s = np.sort(p)
    ok = np.flatnonzero(s <= q * np.arange(1, len(s) + 1) / len(s))
    return float(s[ok[-1]]) if len(ok) else -1.0


# ------------------------------------------------------------------ 1. keresés: feltételek és párjaik
def search(C, Ys: dict[int, np.ndarray], P: Panel):
    """-> [(h, i, j, t_keresés, t_megerősítés)] azokra, amelyek a két első szűrőn átmentek, és a próbák száma."""
    block, iu = BLOCK[P.tf], np.triu_indices(C.shape[2])
    allp, keep = [], []
    for h, Y in Ys.items():
        s1, s2, _ = P.segments(h)
        t1 = pair_stats(C[s1], _demean(Y[s1]), block)
        t2 = pair_stats(C[s2], _demean(Y[s2]), block)
        tested = np.flatnonzero(t1[1][iu] != 0)
        a, b = t1[1][iu][tested], t2[1][iu][tested]
        allp.append(pval(a) if len(a) else np.zeros(0))
        keep += [(h, int(iu[0][k]), int(iu[1][k]), x, y) for k, x, y in zip(tested, a, b)]
    p = np.concatenate(allp) if allp else np.zeros(0)
    if not len(p):
        return [], 0, 0
    lim = bh(p)
    first = [r for r, q in zip(keep, p) if q <= lim]
    return [r for r in first if r[3] * r[4] > 0 and abs(r[4]) > 1.96], len(p), len(first)


def describe(P: Panel, h, i, j, sign) -> dict:
    """A záróvizsga: nem látott időszak, költség után, és egy gyertyával késleltetett belépéssel is."""
    s1, s2, s3 = P.segments(h)
    X = P.C[:, :, i] * P.C[:, :, j]
    _, t, n, _ = pair_stats(X[s3][:, :, None], _demean(P.Y[h][s3]), BLOCK[P.tf])
    _, td, _, _ = pair_stats(X[s3][:, :, None], _demean(P.D[h][s3]), BLOCK[P.tf])
    r = P.R[h][s3]
    m = (X[s3] > 0) & np.isfinite(r)
    if not m.any():
        return {}
    c = P.cost[h][s3][:, :, 0 if sign > 0 else 1]
    net = (sign * r - c)[m]
    base = r[np.isfinite(r)]
    per = [(sign * r - c)[:, j][m[:, j]].mean() for j in range(m.shape[1]) if m[:, j].sum() >= 10]
    return {"minta": P.names[i] if i == j else f"{P.names[i]} ÉS {P.names[j]}", "irany": "fel" if sign > 0 else "le",
            "tav": h, "esetek": int(m.sum()), "t_zaro": round(float(sign * t[0, 0]), 1),
            "t_kesleltetve": round(float(sign * td[0, 0]), 1),
            "talalat%": round(float((sign * r[m] > 0).mean() * 100), 1),
            "alap%": round(float((sign * base > 0).mean() * 100), 1),
            "brutto_bp": round(float(sign * r[m].mean() * 1e4), 1), "netto_bp": round(float(net.mean() * 1e4), 1),
            # egyetlen piac ne vihesse el az átlagot: a piacok mekkora részén nyereséges
            "nyero_piac%": round(float(np.mean(np.array(per) > 0) * 100)) if per else None}


def passed(d) -> bool:
    """A hosszabb távú mintának egy gyertyával később belépve is élnie kell, különben csak a záróár zaja.
    Az egygyertyás minta ennyi késéssel természetes, hogy elfogy, ott a költség utáni nyereség a szűrő."""
    return bool(d) and d["t_zaro"] > 1.65 and d["netto_bp"] > 0 and (d["tav"] == 1 or d["t_kesleltetve"] > 1.0)


def shifted(Y, off):
    return np.roll(Y, off, axis=0)


# ------------------------------------------------------------------ 2. melyik piac követi a másikat
def leadlag(P: Panel, leaders: list[int], Ys, Z=None):
    """Vezető piac múltbeli mozgása × követő piac jövőbeli mozgása, ugyanazzal a két szűrővel."""
    block, Z = BLOCK[P.tf], Z or P.Z
    rows, ps = [], []
    for h, Y in Ys.items():
        if h > 5:
            continue
        s1, s2, _ = P.segments(h)
        for k, zz in Z.items():
            out = []
            for s in (s1, s2):
                y, x = _demean(Y[s]), zz[s][:, leaders]
                nb = math.ceil(len(y) / block)
                S, N = np.zeros((nb, len(leaders), y.shape[1])), np.zeros((nb, len(leaders), y.shape[1]))
                yf, ym, xf, xm = np.nan_to_num(y), np.isfinite(y) * 1.0, np.nan_to_num(x), np.isfinite(x) * 1.0
                for q in range(nb):
                    w = slice(q * block, (q + 1) * block)
                    S[q], N[q] = xf[w].T @ yf[w], xm[w].T @ ym[w]
                out.append(block_t(S, N)[1])
            for a, li in enumerate(leaders):
                for j in range(Y.shape[1]):
                    if out[0][a, j] != 0:
                        rows.append((h, k, li, j, out[0][a, j], out[1][a, j]))
                        ps.append(out[0][a, j])
    if not rows:
        return [], 0, 0
    p = pval(np.array(ps))
    lim = bh(p)
    first = [r for r, q in zip(rows, p) if q <= lim]
    return [r for r in first if r[4] * r[5] > 0 and abs(r[5]) > 1.96], len(rows), len(first)


def describe_lead(P: Panel, h, k, li, j, sign) -> dict:
    s3 = P.segments(h)[2]
    z, r, c = P.Z[k][s3][:, li], P.R[h][s3][:, j], P.cost[h][s3][:, j]
    y, yd = _demean(P.Y[h][s3])[:, j], _demean(P.D[h][s3])[:, j]
    ts = []
    for v in (y, yd):
        ok = np.isfinite(z) & np.isfinite(v)
        blk = np.arange(len(z))[ok] // BLOCK[P.tf]
        nb = blk.max() + 1 if len(blk) else 1
        ts.append(float(block_t(np.bincount(blk, (z * v)[ok], nb), np.bincount(blk, minlength=nb).astype(float))[1]))
    big = np.isfinite(z) & np.isfinite(r) & (np.abs(z) > 1)        # csak a jelentős vezető mozgásra lépnénk
    if big.sum() < 30:
        return {}
    d = np.sign(z[big]) * sign
    net = d * r[big] - np.where(d > 0, c[big, 0], c[big, 1])
    return {"vezeto": P.bars[li].sym, "koveto": P.bars[j].sym, "vezeto_ablak": k, "tav": h,
            "kapcsolat": "azonos irány" if sign > 0 else "ellentétes irány", "esetek": int(big.sum()),
            "t_zaro": round(sign * ts[0], 1), "t_kesleltetve": round(sign * ts[1], 1),
            "talalat%": round(float((d * r[big] > 0).mean() * 100), 1),
            "brutto_bp": round(float((d * r[big]).mean() * 1e4), 1), "netto_bp": round(float(net.mean() * 1e4), 1)}


# ------------------------------------------------------------------ 3. tanuló algoritmus: minden jel egyszerre
def ridge_walk(P: Panel, h: int, lam: float = 300.0, folds: int = 8) -> dict:
    """Minden feltételt egyszerre súlyoz. Mindig csak a múltból tanul, és a következő szakaszt jósolja."""
    T, M, K = P.C.shape
    Y, R, cost = P.Y[h], P.R[h], P.cost[h]
    edges = np.linspace(int(T * 0.4), T, folds + 1).astype(int)
    pred = np.full((T, M), np.nan)
    for a, b in zip(edges[:-1], edges[1:]):
        tr = slice(0, max(a - h - 2, 0))
        y = Y[tr].ravel()
        ok = np.isfinite(y)
        if ok.sum() < 3000:
            continue
        X = P.C[tr].reshape(-1, K)[ok].astype(float)
        mu, ym = X.mean(0), y[ok].mean()
        X -= mu
        w = np.linalg.solve(X.T @ X + lam * h * np.eye(K), X.T @ (y[ok] - ym))
        pred[a:b] = (P.C[a:b].astype(float) - mu) @ w
        pred[a:b][~np.isfinite(Y[a:b])] = np.nan
    ok = np.isfinite(pred)
    if ok.sum() < 1000:
        return {}
    cut = np.nanquantile(np.abs(pred), 0.8)                        # csak a legerősebb ötödnyi jelre lép
    act = ok & (np.abs(pred) >= cut)
    d = np.sign(pred)
    g = d * R
    net = g - np.where(d > 0, cost[:, :, 0], cost[:, :, 1])
    ex = np.where(act, d * _demean(np.where(ok, Y, np.nan)), np.nan)
    _, t, _, _ = pair_stats(act[:, :, None].astype(np.float32), ex, BLOCK[P.tf])
    return {"tav": h, "jelzesek": int(act.sum()), "talalat%": round(float((g[act] > 0).mean() * 100), 1),
            "t": round(float(t[0, 0]), 1), "brutto_bp": round(float(g[act].mean() * 1e4), 1),
            "netto_bp": round(float(net[act].mean() * 1e4), 1)}


# ------------------------------------------------------------------ jelentés
def simple_table(P: Panel, h: int) -> list[dict]:
    """Minden egyszerű feltétel mindhárom időszakban: hányszor ment fel utána az ár az alaphoz képest."""
    out = []
    for k, name in enumerate(P.names):
        row = {"feltetel": name}
        for lab, s in zip(("kereses", "megerosites", "zaro"), P.segments(h)):
            r = P.R[h][s]
            m = np.isfinite(r)
            hit = m & (P.C[s][:, :, k] > 0)
            row[lab] = round(float((r[hit] > 0).mean() * 100 - (r[m] > 0).mean() * 100), 1) if hit.sum() > 50 else None
        out.append(row)
    return out


def analyse(P: Panel, label: str, n_null: int, say, rng) -> dict:
    hs = list(P.Y)
    found, tried, first = search(P.C, P.Y, P)
    rows = [d for h, i, j, t1, _ in found if (d := describe(P, h, i, j, int(np.sign(t1))))]
    win = sorted([d for d in rows if passed(d)], key=lambda d: -d["t_zaro"])
    T = len(P.times)
    null = []
    for off in rng.integers(T // 10, T - T // 10, n_null):
        null.append(len(search(P.C, {h: shifted(P.Y[h], int(off)) for h in hs}, P)[0]))
    u = "nap" if P.tf == "D1" else "óra"
    say(f"\n=== {label} | {len(P.bars)} piac | keresés {P.dates()[0]}-tól, megerősítés {P.dates()[1]}-tól, "
        f"záróvizsga {P.dates()[2]}-tól {P.dates()[3]}-ig ===")
    say(f"kipróbált minta: {tried} | keresésen átment: {first} | megerősítésen is: {len(found)} | "
        f"ugyanez értelmetlen (eltolt) adaton átlagosan: {np.mean(null) if null else 0:.1f} (legtöbb: {max(null, default=0)}) | "
        f"záróvizsgán és költség után is nyerő: {len(win)}")
    for d in win[:15]:
        say(f"  {d['minta']} -> {d['irany']} {d['tav']} {u}n belül: {d['talalat%']}% (alap {d['alap%']}%), "
            f"{d['esetek']} eset, nettó {d['netto_bp']} bp, t {d['t_zaro']}, a piacok {d.get('nyero_piac%', '?')}%-án nyerő")
    models = [m for h in hs if (m := ridge_walk(P, h))]
    for m in models:
        say(f"  tanuló algoritmus, {m['tav']} {u}: {m['jelzesek']} jelzés, {m['talalat%']}% találat, "
            f"bruttó {m['brutto_bp']} bp, nettó {m['netto_bp']} bp, t {m['t']}")
    now = [{"piac": b.sym, "minta": d["minta"], "irany": d["irany"], "tav": d["tav"], "talalat%": d["talalat%"]}
           for d in win for b in P.bars if all(x in P.last[b.sym] for x in d["minta"].split(" ÉS "))]
    if now:
        say("  MOST AKTÍV: " + "; ".join(f"{x['piac']} {x['irany']} ({x['minta']}, {x['tav']} {u})" for x in now[:30]))
    return {"piacok": [b.sym for b in P.bars], "idoszakok": P.dates(), "kiprobalt": tried, "kereses_utan": first,
            "megerositve": len(found), "veletlen_atlag": float(np.mean(null)) if null else None,
            "veletlen_max": max(null, default=None), "nyertes": win, "elbukott_zaron": [d for d in rows if not passed(d)][:40],
            "modell": models, "most_aktiv": now, "egyszeru": simple_table(P, hs[1])}


LEADERS = ("XAUUSD XAGUSD XPTUSD COPPER ALUMINIUM US500 USTEC DE40 EUSTX50 JPN225 EURUSD GBPUSD USDJPY AUDUSD "
           "USDCAD USDCHF NZDUSD USDCNH USDMXN USDZAR AAPL MSFT INTC NVDA").split()


def run(folder: Path, n_null: int = 20, seed: int = 0) -> dict:
    rng, lines, res = np.random.default_rng(seed), [], {}

    def say(x=""):
        lines.append(x)
        print(x, flush=True)

    for tf in ("D1", "H1"):
        bars, bad = load(folder, tf)
        if not bars:
            continue
        say(f"\n######## {tf}: {len(bars)} piac, kihagyva: {', '.join(bad) or 'nincs'}")
        groups = {c: [b for b in bars if b.cls == c] for c in sorted({b.cls for b in bars})}
        groups["MINDEN piac"] = bars
        for name, g in groups.items():
            P = Panel(g, tf, HORIZONS[tf])
            res[f"{tf} {name}"] = analyse(P, f"{tf} {name}", n_null, say, rng)
        lead = [i for i, b in enumerate(bars) if b.sym.upper() in LEADERS]
        if len(bars) > 1 and lead:
            found, tried, first = leadlag(P, lead, P.Y)
            null = [len(leadlag(P, lead, {h: shifted(y, int(o)) for h, y in P.Y.items()})[0])
                    for o in rng.integers(len(P.times) // 10, len(P.times) * 9 // 10, max(n_null // 4, 1))]
            rows = [d for h, k, li, j, t1, _ in found if (d := describe_lead(P, h, k, li, j, int(np.sign(t1))))]
            win = sorted([d for d in rows if passed(d)], key=lambda d: -d["t_zaro"])
            say(f"\n=== {tf} MELYIK PIAC KÖVETI A MÁSIKAT | {len(lead)} vezető ===")
            say(f"kipróbált kapcsolat: {tried} | keresésen átment: {first} | megerősítésen is: {len(found)} | "
                f"értelmetlen adaton átlagosan: {np.mean(null):.1f} (legtöbb: {max(null)}) | záróvizsgán, költség után nyerő: {len(win)}")
            for d in win[:25]:
                say(f"  {d}")
            res[f"{tf} vezeto-koveto"] = {"kiprobalt": tried, "kereses_utan": first, "megerositve": len(found),
                                          "veletlen_atlag": float(np.mean(null)), "nyertes": win,
                                          "elbukott_zaron": [d for d in rows if not passed(d)][:40]}
    (folder / "mintak.txt").write_text("\n".join(lines), encoding="utf-8")
    (folder / "mintak.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trader.mintakereso", description=__doc__.split("\n")[0])
    ap.add_argument("mappa", type=Path)
    ap.add_argument("--kontroll", type=int, default=20, help="ennyi eltolt (értelmetlen) kontrollkeresés")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    run(a.mappa, a.kontroll)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
