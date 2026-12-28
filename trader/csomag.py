"""Több független módszer egy csomagban: mekkora hozamot és visszaesést ad, mekkora áttétel a legjobb, és mit érne
egy prop cég vizsgáján.

    python -m trader.csomag eredmenyek/csomag/konyvek_mt5.csv eredmenyek/csomag/konyvek_kripto.csv eredmenyek/csomag

A csomag tagjai előre, a szakirodalom alapján rögzítettek, egyenlő kockázattal; nincs utólagos súlyozás.
A múltbeli eredményből a jövőre a felét számítjuk ("óvatos"), mert a módszereket a múlt ismeretében választottuk."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

from .piacteszt import stats

START = 584.0
MEMBERS = {"nemesfémek, csak emelkedő trendben": "nemesfem|200 napos szűrő (long)",
           "tőzsdeindexek tartása": "index|sima tartás (long)",
           "trendkövetés sok piacon": "szeles|trendkövetés 1/3/12 hó (long+short)",
           "kriptó trendkövetés": "trendkövetés le-fel",
           "kriptó díjkülönbözet": "magas díjú eladása, alacsony vétele"}
RISKS = (0.10, 0.20, 0.30, 0.50, 0.80, 1.20)
DAYS = 252


def read(path: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    rows = list(csv.reader(open(path, encoding="utf-8")))
    x = np.array([[float(v) if v else np.nan for v in r] for r in rows[1:]])
    return x[:, 0].astype(np.int64), {k: x[:, i] for i, k in enumerate(rows[0]) if i}


def merge(mt5: Path, crypto: Path) -> tuple[np.ndarray, np.ndarray]:
    """Közös napok; a hétvégi kriptóhozam a következő tőzsdenaphoz adódik."""
    d1, a = read(mt5)
    d2, b = read(crypto)
    lo, hi = d2[60], min(d1[-1], d2[-1])
    m = (d1 >= lo) & (d1 <= hi)
    days = d1[m]
    out = []
    for key in MEMBERS.values():
        if key in a:
            out.append(np.nan_to_num(a[key][m]))
        else:
            q = (d2 > days[0] - 1) & (d2 <= hi)
            out.append(np.bincount(np.searchsorted(days, d2[q]), np.nan_to_num(b[key][q]), len(days))[:len(days)])
    return days, np.column_stack(out)


def risk_scaled(x: np.ndarray, n: int = 120) -> np.ndarray:
    """Minden tag évi 10%-os szórásra hozva, csak a megelőző n nap szórásából."""
    cs = np.cumsum(np.r_[np.zeros((1, x.shape[1])), x * x], axis=0)
    v = np.sqrt((cs[n:-1] - cs[:-n - 1]) / n)
    return x[n:] * np.minimum(0.10 / np.sqrt(DAYS) / np.maximum(v, 1e-6), 10)


def paths(r: np.ndarray, years: int, n: int, seed: int = 1, block: int = 20) -> np.ndarray:
    """Egyhónapos blokkokban újramintavett napi hozamok, (n, nap)."""
    rng = np.random.default_rng(seed)
    k = years * DAYS // block + 1
    s = rng.integers(0, len(r) - block, (n, k))
    return r[(s[:, :, None] + np.arange(block)).reshape(n, -1)][:, :years * DAYS]


def grow(p: np.ndarray) -> dict:
    eq = np.cumprod(np.maximum(1 + p, 0), axis=1)
    peak = np.maximum.accumulate(np.maximum(eq, 1), axis=1)
    dd = (1 - eq / peak).max(1)
    yrs = p.shape[1] / DAYS
    e = eq[:, -1]
    return {"tipikus_evi%": round(100 * (float(np.median(e)) ** (1 / yrs) - 1), 1),
            "tipikus_visszaeses%": round(100 * float(np.median(dd))), "rossz_visszaeses%": round(100 * float(np.quantile(dd, .95))),
            "felezve%": round(100 * float((dd >= 0.5).mean())), "duplazva%": round(100 * float((e >= 2).mean())),
            "tipikus_napi_dollar": round(float(START * (np.median(e) ** (1 / yrs) - 1) / DAYS), 2)}


def exam(p: np.ndarray, size: float, fee: float, share: float = 0.8, intraday: float = 1.3):
    """Kétlépcsős vizsga (cél 10%, majd 5%; napi 5%, összesen 10% veszteséghatár), utána egy év megbízott számla havi
    kifizetéssel. Vissza: (nettó pénz, átment, kapott kifizetést, a vizsga vagy a számla vége napban). intraday: a nap közbeni veszteség a napi záróveszteség ennyiszerese."""
    n, days = p.shape
    phase, eq, paid = np.zeros(n, int), np.ones(n), np.zeros(n)
    dead, age, got = np.zeros(n, bool), np.zeros(n, int), np.zeros(n, bool)
    funded_ever, end = np.zeros(n, bool), np.full(n, days)
    for i in range(days):
        live = ~dead & (age < DAYS)
        x = np.where(live, p[:, i], 0)
        low = eq + np.minimum(x, 0) * intraday
        eq = eq + x
        bad = live & ((x * intraday < -0.05) | (low < 0.90))
        dead |= bad
        end[bad] = i + 1
        ok = live & ~bad
        for ph, goal in ((0, 1.10), (1, 1.05)):
            up = ok & (phase == ph) & (eq >= goal)
            phase[up] = ph + 1
            eq[up] = 1.0
            ok &= ~up
        funded_ever |= phase == 2
        f = ok & (phase == 2)
        age[f] += 1
        pay = f & (age % 21 == 0) & (eq > 1)
        paid[pay] += (eq[pay] - 1) * size * share + np.where(got[pay], 0, fee)
        got |= pay
        eq[pay] = 1.0
    return paid - fee, funded_ever, got, end


def prop(p: np.ndarray, size: float, fee: float) -> dict:
    net, funded_ever, got, _ = exam(p, size, fee)
    return {"atment%": round(100 * float(funded_ever.mean())), "kapott_kifizetest%": round(100 * float(got.mean())),
            "atlag_netto": round(float(net.mean())), "tipikus_netto": round(float(np.median(net))),
            "jo_10%_netto": round(float(np.quantile(net, 0.9)))}


def attempts(r: np.ndarray, size: float, fee: float, tries: int, years: int = 6, n: int = 4000, seed: int = 5) -> dict:
    """Egymás utáni próbálkozások: új díjat csak akkor fizet, ha az előző számla elveszett, és belefér az időbe."""
    total, used, paid_once, spent = np.zeros(n), np.zeros(n, int), np.zeros(n, bool), np.zeros(n)
    for k in range(tries):
        net, _, got, end = exam(paths(r, years, n, seed=seed + k), size, fee)
        go = used < years * DAYS / 2                   # a futamidő második felében már nem kezd újat
        total += np.where(go, net, 0)
        spent += np.where(go, fee, 0)
        paid_once |= go & got
        used += np.where(go, end, 0)
    return {"szamla": round(size), "probalkozas": tries, "elkoltott_dij": round(float(spent.mean())),
            "kapott_kifizetest%": round(100 * float(paid_once.mean())), "pluszban_zart%": round(100 * float((total > 0).mean())),
            "tipikus_netto": round(float(np.median(total))), "atlag_netto": round(float(total.mean())),
            "jo_10%_netto": round(float(np.quantile(total, .9)))}


def luck(r: np.ndarray, n: int = 20_000, block: int = 20) -> dict:
    """Mekkora eséllyel adna egy valójában nulla előnyű csomag ilyen jó eredményt, és mekkora a bizonytalanság?"""
    sh = lambda q: q.mean(1) / q.std(1) * np.sqrt(DAYS)
    own = float(r.mean() / r.std() * np.sqrt(DAYS))
    rng = np.random.default_rng(9)
    k = len(r) // block + 1
    f = lambda z: np.concatenate([sh(z[(rng.integers(0, len(z) - block, (500, k))[:, :, None] + np.arange(block)).reshape(500, -1)])
                                  for _ in range(n // 500)])
    q = f(r)
    return {"sharpe": round(own, 2), "szerencsebol%": round(100 * float((f(r - r.mean()) >= own).mean()), 1),
            "90%_savja": [round(float(np.quantile(q, x)), 2) for x in (.05, .95)]}


def show(rows: list[dict]) -> list[str]:
    return [" | ".join(f"{k:>20s}" for k in rows[0])] + [" | ".join(f"{v!s:>20}" for v in r.values()) for r in rows]


def main(mt5: Path, crypto: Path, out: Path) -> None:
    days, raw = merge(mt5, crypto)
    x = risk_scaled(raw)
    days = days[-len(x):]
    names = list(MEMBERS)
    L, res = [f"közös időszak: {np.datetime64(int(days[0]), 'D')} - {np.datetime64(int(days[-1]), 'D')}"], {}
    for sub, title in ((slice(None), "minden módszer együtt"), (slice(0, 3), "csak MT5-ön elérhető (első három)")):
        y = x[:, sub]
        for i, k in enumerate(names[sub]):
            s = stats(days, y[:, i])
            L.append(f"  {k:38s} Sharpe {s['sharpe']:5.2f} (t {s['t']}) hozam {s['hozam10']}%/év 10% szórásnál, visszaesés {s['dd10']}%")
        c = y.mean(1)
        s = stats(days, c)
        L += [f"{title}: Sharpe {s['sharpe']:.2f} (t {s['t']}), hozam {s['hozam10']}%/év 10% szórásnál, visszaesés {s['dd10']}%",
              f"szerencsepróba: {luck(c)}", "együttmozgás: " + np.array2string(np.corrcoef(y.T), precision=2, suppress_small=True).replace("\n", " ")]
        unit = c / c.std() / np.sqrt(DAYS)
        for edge, label in ((1.0, "múltbeli eredmény"), (0.5, "óvatos: az előny fele")):
            z = unit - unit.mean() * (1 - edge)
            p = paths(z, 3, 6000)
            rows = [{"eves_szoras%": round(100 * v), **grow(p * v)} for v in RISKS]
            L += ["", f"{title}, {label}, 3 év, újramintavett napokból"] + show(rows)
            res[f"{title}, {label}"] = {"stats": s, "attetel": rows}
            q = paths(z, 6, 3000, seed=2)
            pr = [{"eves_szoras%": round(100 * v), **prop(q * v, 100_000, 540 * 1.17)} for v in (0.05, 0.10, 0.15, 0.20, 0.30)]
            L += [f"prop vizsga, 100 000 dolláros számla, 540 euró díj ({label})"] + show(pr)
            res[f"{title}, {label}"]["prop"] = pr
        L.append("")
    # az MT5-ön elérhető rész, óvatos előnnyel, évi 10% ingadozással; díjak dollárban (89, 250 és 439 euró)
    L.append("prop vizsga 200 000 Ft-ból, egymás utáni próbálkozásokkal, legfeljebb hat év")
    for edge, label in ((0.5, "óvatos előny"), (0.0, "előny nélkül")):
        z = (unit - unit.mean() * (1 - edge)) * 0.10
        rows = [attempts(z, *q) for q in ((10_000, 89 * 1.17, 5), (25_000, 250 * 1.17, 2), (100_000, 439 * 1.17, 1))]
        L += [label] + show(rows)
        res["próbálkozások, " + label] = rows
    none = paths(unit - unit.mean(), 6, 3000, seed=3)
    pr = [{"eves_szoras%": round(100 * v), **prop(none * v, 100_000, 540 * 1.17)} for v in (0.05, 0.10, 0.15, 0.20, 0.30)]
    L += ["prop vizsga előny NÉLKÜL"] + show(pr)
    res["prop előny nélkül"] = pr
    print("\n".join(L))
    (out / "csomag.txt").write_text("\n".join(L), encoding="utf-8")
    (out / "csomag.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main(*map(Path, sys.argv[1:4]))
