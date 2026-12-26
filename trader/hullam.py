"""Hullámminták másodperces adaton: „2-3 hullám után venni vagy eladni”, valódi bid/ask árral.

    python -m trader.hullam letolt adat\\tick --honap 6     # tickek az MT5-ből, 5 másodperces gyertyákba (csak olvas)
    python -m trader.hullam teszt  adat\\tick               # hullam.txt és hullam.json

Elvek:
- a hullámokat fordulópontok adják; egy forduló csak akkor számít, amikor az ár már visszafordult róla (nem lát előre);
- a szabályok ELŐRE rögzítettek, a mintákat egyszer mérjük, az adatokon nem hangoljuk;
- belépés a jelzés utáni gyertya nyitóján: vétel az ask, eladás a bid áron; stop a hullám végén;
- ha egy gyertyában a stop és a cél is elérhető, a stopot vesszük;
- bruttó = középáron, nettó = valódi spreaddel, „jutalékkal” = a szokásos ECN-jutalékkal is.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

SYMBOLS = "EURUSD GBPUSD USDJPY AUDUSD USDCAD EURJPY GBPJPY XAUUSD XAGUSD US500 USTECH100M DE40".split()
STEP = 5                       # másodperc / gyertya
MINUTE = 60 // STEP
COLS = ("t", "bo", "bh", "bl", "bc", "ao", "ah", "al", "ac")
SCALES = {"kicsi (másodperc-perc)": (2.0, 30 * 60), "nagyobb (több perc)": (5.0, 2 * 3600)}   # forduló mérete, időkorlát
TARGETS = (1.0, 2.0)           # cél a stop távolságának hányszorosa
COMMISSION_BP = {"index": 0.0, "egyeb": 0.6}      # oda-vissza, kb. 6-7 $ / 100 000 $
GAP = 600                      # ennyi másodperc szünet után új hullámszámlálás
SHAPE = ("kicsi", "közepes", "teljes")


def group(sym: str) -> str:
    if sym.startswith("BTC"):
        return "kripto"
    return "nemesfem" if sym.startswith(("XA", "PAXG")) else "deviza" if len(sym) == 6 or sym == "EURUSDT" else "index"


# ------------------------------------------------------------------ adat
def to_bars(ms, bid, ask) -> dict[str, np.ndarray]:
    ok = (bid > 0) & (ask >= bid)
    ms, bid, ask = ms[ok], bid[ok], ask[ok]
    if not len(ms):
        return {k: np.array([]) for k in COLS}
    b = ms // (STEP * 1000)
    s = np.flatnonzero(np.r_[True, b[1:] != b[:-1]])
    e = np.r_[s[1:], len(b)] - 1
    out = {"t": b[s] * STEP}
    for p, x in (("b", bid), ("a", ask)):
        out |= {p + "o": x[s], p + "h": np.maximum.reduceat(x, s), p + "l": np.minimum.reduceat(x, s), p + "c": x[e]}
    return out


def download(out: Path, months: int) -> None:
    import MetaTrader5 as mt5
    if not mt5.initialize():
        raise SystemExit(f"Az MT5 nem érhető el: {mt5.last_error()}. Indítsd el az asztali ikonról.")
    out.mkdir(parents=True, exist_ok=True)
    today = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    for sym in SYMBOLS:
        if not mt5.symbol_select(sym, True):
            print(f"{sym}: nincs ilyen piac")
            continue
        for back in range(months):
            hi = today - timedelta(days=30 * back)
            f = out / f"{sym}.{(hi - timedelta(days=30)):%Y%m%d}.npz"
            if f.exists():
                continue
            days = []
            for d in range(30, 0, -1):
                a = hi - timedelta(days=d)
                if a.weekday() == 5:
                    continue
                k = None
                for _ in range(3):
                    k = mt5.copy_ticks_range(sym, a, a + timedelta(days=1) - timedelta(milliseconds=1), mt5.COPY_TICKS_INFO)
                    if k is not None and len(k):
                        break
                    time.sleep(1)
                if k is not None and len(k):
                    days.append(to_bars(k["time_msc"].astype(np.int64), k["bid"], k["ask"]))
            if not days:
                print(f"{sym}: {hi:%Y-%m-%d} előtt nincs több tick")
                break
            np.savez_compressed(f, **{c: np.concatenate([x[c] for x in days]) for c in COLS})
            print(f"{sym} {f.name}: {sum(len(x['t']) for x in days)} gyertya, {len(days)} nap", flush=True)


def load(folder: Path) -> dict[str, dict]:
    out = {}
    for sym in sorted({f.name.split(".")[0] for f in folder.glob("*.npz")}):
        parts = [np.load(f) for f in sorted(folder.glob(f"{sym}.*.npz"))]
        if parts:
            d = {c: np.concatenate([p[c] for p in parts]) for c in COLS}
            _, u = np.unique(d["t"], return_index=True)
            out[sym] = {c: x[u] for c, x in d.items()}
    return out


# ------------------------------------------------------------------ hullámok
def swing_size(t, mid) -> np.ndarray:
    """Az elmúlt óra átlagos egyperces elmozdulása; ehhez mérjük, mi számít hullámnak."""
    n, w = len(mid), 60 * MINUTE
    out = np.full(n, np.nan)
    if n <= w + MINUTE:
        return out
    c = np.r_[0.0, np.cumsum(np.abs(mid[MINUTE:] - mid[:-MINUTE]))]
    out[w + MINUTE - 1:] = (c[w:] - c[:-w]) / w
    return out


def pivots(t, mid, theta) -> list[tuple[int, float, int, int]]:
    """(hely, ár, +1 csúcs / -1 mélypont, a gyertya, ahol kiderült). Szünetnél None választja el a szakaszokat."""
    out, hi, lo, ih, il, d = [], None, None, 0, 0, 0
    prev = None
    for i, (ti, p, th) in enumerate(zip(t.tolist(), mid.tolist(), theta.tolist())):
        if th != th or th <= 0:
            prev = ti
            continue
        if hi is None or ti - prev > GAP:
            if out and out[-1] is not None:
                out.append(None)
            hi = lo = p
            ih = il = i
            d = 0
        prev = ti
        if p > hi:
            hi, ih = p, i
        if p < lo:
            lo, il = p, i
        if d >= 0 and hi - p >= th:
            out.append((ih, hi, 1, i))
            d, lo, il = -1, p, i
        elif d <= 0 and p - lo >= th:
            out.append((il, lo, -1, i))
            d, hi, ih = 1, p, i
    return out


def signals(p: list[float], th: float) -> list[tuple[str, bool, float]]:
    """p: a fordulók úgy tükrözve, hogy az utolsó mélypont legyen, vagyis a jelzés mindig vétel (tükörképe eladás).
    Vissza: (minta, kell-e kitörés az utolsó csúcs fölé, stop szintje)."""
    out = []
    if len(p) < 7:
        return out
    L0, H1, L1, H2, L2, H3 = (p[-k] for k in range(1, 7))
    w = H1 - L1
    r = (H1 - L0) / w
    if L1 < L2 and 0.38 <= r <= 0.79:
        out.append(("1-2 hullám után a 3. hullám, kitöréskor", True, L0))
    if H1 > H2 > H3 and L0 > L1 > L2:
        out.append(("három emelkedő hullám, beszállás a visszahúzódásban", False, L0))
    if H1 < H2 and L0 < L1 and H2 - L0 <= 0.62 * (H2 - L2):
        out.append(("ABC visszahúzódás vége trendirányba", False, L0))
    if H3 > H2 > H1 and L2 > L1 > L0 and H1 < L2 and H2 - L1 >= min(H3 - L2, H1 - L0):
        out.append(("öt hullám vége, fordulóra", False, L0))
    if L2 > L1 > L0 and H2 > H1 and L1 - L0 < L2 - L1:
        out.append(("három gyengülő lökés, fordulóra", False, L0))
    if H2 > H1 and abs(L0 - L1) <= 0.25 * w:
        out.append(("dupla alj / dupla tető, kitöréskor", True, min(L0, L1)))
    if L1 < L2 and L1 < L0 and abs(L2 - L0) <= 0.35 * w and abs(H2 - H1) <= 0.35 * w:
        out.append(("fej-váll, kitöréskor", True, L0))
    if w >= 3 * th and r < 0.38:
        out.append(("zászló nagy lökés után, kitöréskor", True, L0))
    return out


def shape(p: list[float]) -> tuple[int, int, int] | None:
    """Az utolsó négy hullám alakja: mindegyik mekkora részét vette vissza az előzőnek."""
    if len(p) < 5:
        return None
    x = np.abs(np.diff(p[-5:]))
    return tuple(int(np.searchsorted((0.5, 1.0), x[k] / x[k - 1])) for k in (3, 2, 1))


# ------------------------------------------------------------------ kötés
def exit_trade(d, i, s, stop, R, limit):
    """Belépés az i. gyertya nyitóján. Vissza: (bruttó, nettó) árkülönbség. s=+1 vétel, -1 eladás."""
    t = d["t"]
    entry = d["ao"][i] if s > 0 else d["bo"][i]
    m0 = (d["ao"][i] + d["bo"][i]) / 2
    risk = s * (m0 - stop)
    if risk <= 0:
        return None
    goal = m0 + s * R * risk
    j = i + int(np.searchsorted(t[i:i + limit // STEP + 2], t[i] + limit))
    j = min(j, len(t) - 1)
    g = np.flatnonzero(np.diff(t[i:j + 1]) > GAP)
    if len(g):
        j = i + int(g[0])
    if j <= i:
        return None
    # záráskor a másik oldal ára számít: vételt a biden, eladást az asken zárunk
    side = "b" if s > 0 else "a"
    adverse, favor = d[side + ("l" if s > 0 else "h")][i:j + 1], d[side + ("h" if s > 0 else "l")][i:j + 1]
    a, b = np.flatnonzero(s * (adverse - stop) <= 0), np.flatnonzero(s * (favor - goal) >= 0)
    ia, ib = (a[0] if len(a) else 10**9), (b[0] if len(b) else 10**9)
    if ia == ib == 10**9:
        k, x = j, d[side + "c"][j]
    elif ia <= ib:
        k = i + ia
        x = stop if ia == 0 else s * min(s * stop, s * d[side + "o"][k])
    else:
        k, x = i + ib, goal
    half = (d["ac"][k] - d["bc"][k]) / 2
    return s * (x + s * half - m0), s * (x - entry), risk


def study(sym: str, d: dict, delay: int = 1) -> tuple[list, list]:
    """trades: (minta, méret, cél, nap, bruttó bp, nettó bp, kockázat bp); forms: (méret, alak, nap, fel?, bp, költség bp)."""
    mid = (d["bc"] + d["ac"]) / 2
    t, base = d["t"], swing_size(d["t"], mid)
    trades, forms = [], []
    for scale, (m, limit) in SCALES.items():
        th = m * base
        seq: list = []
        for q in pivots(t, mid, th):
            if q is None:
                seq = []
                continue
            seq = (seq + [q])[-8:]
            k = q[3]
            s = -q[2]                              # mélypont után vétel
            p = [s * x[1] for x in seq]
            i = k + delay
            if i + 2 >= len(t) or t[i] - t[k] > 60:
                continue
            day = int(t[k] // 86400)
            sh = shape(p)
            if sh is not None:
                m0 = (d["ao"][i] + d["bo"][i]) / 2
                e = i + int(np.searchsorted(t[i:i + limit // STEP + 2], t[i] + limit))
                mv = s * (mid[i:min(e, len(t))] - m0)
                hit = np.flatnonzero(np.abs(mv) >= th[k])
                if len(hit):
                    forms.append((scale, sh, day, bool(mv[hit[0]] > 0), float(mv[hit[0]] / m0 * 1e4),
                                  float((d["ao"][i] - d["bo"][i]) / m0 * 1e4)))
            for name, breakout, stop in signals(p, float(th[k])):
                j = i
                if breakout:                       # kitörés az utolsó csúcs fölé, amíg a stop szintje áll
                    e = k + int(np.searchsorted(t[k:k + limit // STEP + 2], t[k] + limit))
                    seg = s * mid[k + 1:min(e, len(t))]
                    up, dn = np.flatnonzero(seg > p[-2]), np.flatnonzero(seg < stop)
                    if not len(up) or (len(dn) and dn[0] < up[0]):
                        continue
                    j = k + 1 + int(up[0]) + delay
                    if j + 2 >= len(t) or t[j] - t[k] > limit + GAP:
                        continue
                for R in TARGETS:
                    x = exit_trade(d, j, s, s * stop, R, limit)
                    if x:
                        trades.append((name, scale, R, day, *(float(v / mid[k] * 1e4) for v in x)))
    return trades, forms


# ------------------------------------------------------------------ összesítés
def day_t(day, x) -> float:
    u, inv = np.unique(day, return_inverse=True)
    if len(u) < 10:
        return 0.0
    s = np.bincount(inv, x)
    return float(s.mean() / s.std() * np.sqrt(len(u))) if s.std() else 0.0


def run(folder: Path) -> dict:
    data = load(folder)
    lines: list[str] = []

    def say(x=""):
        print(x, flush=True)
        lines.append(x)

    rows, forms = [], []
    say("=== Mennyi a költség egy átlagos hullámhoz képest ===")
    info = {}
    for sym, d in data.items():
        mid = (d["bc"] + d["ac"]) / 2
        spread, base = float(np.median((d["ac"] - d["bc"]) / mid) * 1e4), float(np.nanmedian(swing_size(d["t"], mid) / mid) * 1e4)
        days = len(np.unique(d["t"] // 86400))
        info[sym] = {"napok": days, "spread_bp": round(spread, 2), "perces_mozgas_bp": round(base, 2)}
        say(f"{sym:11s} {days:4d} nap | jellemző spread {spread:5.2f} bp | átlagos egyperces mozgás {base:5.2f} bp")
        tr, fo = study(sym, d)
        fee = COMMISSION_BP["index" if group(sym) == "index" else "egyeb"]
        rows += [(sym, *r[:6], r[5] - fee, r[6]) for r in tr]
        forms += [(sym, *f, fee) for f in fo]
        print(f"  {len(tr)} kötés", file=sys.stderr, flush=True)
    res = {"piacok": info, "mintak": [], "alakok": []}
    if not rows:
        say("Nincs kiértékelhető kötés.")
        return res
    sym, name, scale, R, day = (np.array([r[k] for r in rows]) for k in range(5))
    gross, net, netc, risk = (np.array([r[k] for r in rows], float) for k in range(5, 9))
    grp = np.array([group(s) for s in sym])
    cut = np.quantile(np.unique(day), (0.6, 0.8))
    say("\nbp = 0,01%. A t legalább 3 kell a bizonyítékhoz, mert sok mintát mérünk egyszerre. A három szakasz: első 60%, "
        "következő 20%, utolsó 20%.")
    for sc in SCALES:
        for r_ in TARGETS:
            say(f"\n=== {sc} hullámok, cél = {r_:g} x kockázat ===")
            for nm in sorted(set(name)):
                for g in ("mind", "deviza", "nemesfem", "index", "kripto"):
                    m = (name == nm) & (scale == sc) & (R == r_) & ((grp == g) | (g == "mind"))
                    if m.sum() < 100:
                        continue
                    seg = [netc[m & (day <= cut[0])], netc[m & (day > cut[0]) & (day <= cut[1])], netc[m & (day > cut[1])]]
                    row = {"minta": nm, "meret": sc, "cel": r_, "csoport": g, "kotes": int(m.sum()),
                           "nyero%": round(float((netc[m] > 0).mean() * 100), 1),
                           "brutto_bp": round(float(gross[m].mean()), 3), "t_brutto": round(day_t(day[m], gross[m]), 1),
                           "netto_bp": round(float(net[m].mean()), 3), "jutalekkal_bp": round(float(netc[m].mean()), 3),
                           "t_jutalekkal": round(day_t(day[m], netc[m]), 1), "kockazat_bp": round(float(risk[m].mean()), 2),
                           "szakaszok_bp": [round(float(x.mean()), 2) if len(x) else None for x in seg]}
                    row["nyertes"] = bool(row["t_jutalekkal"] >= 3 and all(x is not None and x > 0 for x in row["szakaszok_bp"]))
                    res["mintak"].append(row)
                    say(f"{'**' if row['nyertes'] else '  '}{nm:52s} {g:8s} {row['kotes']:7d} kötés | nyerő {row['nyero%']:4.1f}% | "
                        f"bruttó {row['brutto_bp']:+.2f} bp (t {row['t_brutto']:+.1f}) | spreaddel {row['netto_bp']:+.2f} | "
                        f"jutalékkal {row['jutalekkal_bp']:+.2f} (t {row['t_jutalekkal']:+.1f}) | szakaszok {row['szakaszok_bp']}")
    fs, fk, fd = (np.array([f[k] for f in forms]) for k in (1, 3, 4))
    fm = np.array(["/".join(SHAPE[i] for i in f[2]) for f in forms])
    fx, fc = np.array([f[5] for f in forms]), np.array([f[6] + f[7] for f in forms])
    say("\n=== Az utolsó négy hullám minden lehetséges alakja: merre indul el előbb egy hullámnyit? ===")
    say("Az alak: az utolsó / utolsó előtti / az előtti hullám mekkora részét vette vissza az előzőnek. "
        "A tükörképek összevonva, a „folytatás” az éppen elindult irány.")
    for sc in SCALES:
        for a in sorted(set(fm)):
            m = (fs == sc) & (fm == a)
            if m.sum() < 300:
                continue
            tr = m & (fk <= cut[0])
            sgn = 1 if fx[tr].mean() >= 0 else -1  # az irányt csak az első 60% dönti el
            te = m & (fk > cut[0])
            if te.sum() < 100:
                continue
            row = {"meret": sc, "alak": a, "esetek": int(m.sum()), "irany": "folytatás" if sgn > 0 else "fordulat",
                   "talalat_elso60%": round(float((fd[tr] == (sgn > 0)).mean() * 100), 1),
                   "talalat_utolso40%": round(float((fd[te] == (sgn > 0)).mean() * 100), 1),
                   "brutto_bp": round(float(sgn * fx[te].mean()), 3), "koltseg_bp": round(float(fc[te].mean()), 2),
                   "t": round(day_t(fk[te], sgn * fx[te]), 1), "t_netto": round(day_t(fk[te], sgn * fx[te] - fc[te]), 1)}
            res["alakok"].append(row)
            say(f"  {sc[:7]:7s} {a:28s} {row['esetek']:7d} eset -> {row['irany']:9s} találat {row['talalat_elso60%']}% / "
                f"{row['talalat_utolso40%']}% | bruttó {row['brutto_bp']:+.2f} bp (t {row['t']:+.1f}), költség {row['koltseg_bp']:.2f} bp")
    win = [r for r in res["mintak"] if r["nyertes"]]
    say(f"\nKipróbált minta: {len(res['mintak'])}, költség után minden szakaszban nyerő (t >= 3): {len(win)}; "
        f"hullámalak: {len(res['alakok'])}, költség után nyerő (t >= 3): {sum(r['t_netto'] >= 3 for r in res['alakok'])}")
    (folder / "hullam.txt").write_text("\n".join(lines), encoding="utf-8")
    (folder / "hullam.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mit", choices=("letolt", "teszt"))
    ap.add_argument("mappa", type=Path)
    ap.add_argument("--honap", type=int, default=6)
    a = ap.parse_args(argv)
    if a.mit == "letolt":
        download(a.mappa, a.honap)
    else:
        run(a.mappa)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
