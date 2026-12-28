"""Napi megállás szabálya: nagy áttétel, megállás napi nyereségnél, illetve napi veszteségnél.

    python -m trader.napistop <mappa>        # a trader.hullam vagy a trader.nyilvanos mappája; napistop.txt és .json

Egy nap egy pozíció nyílik; akkor zárul, ha a napi eredmény eléri a nyereségcélt vagy a veszteséghatárt, egyébként nap
végén. Valódi bid/ask gyertyákon: a vétel ask áron nyit és bid áron zár. A veszteséghatár résnél rosszabb áron
teljesül. Ha egy gyertyán belül mindkettő elérhető volt, a veszteség számít. Belépés:
- véletlen: véletlen idő és irány (sokszor megismételve);
- csak erős jelzés: négy óra alatt a szokásosnál kétszer nagyobb mozgás, a 20 napos trend irányában (vagy ellene)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from .hullam import COMMISSION_BP, group, load
from .oktatok import ny_time

START, WIN, LOSS = 584.0, 25.0, 30.0
LEVERS = (3, 5, 10, 20, 50, 100)
GRID = np.geomspace(300, 200_000, 60)           # kötésérték dollárban
HOURS = (3, 15.5)                               # New York-i idő: londoni nyitástól, zárás legkésőbb a nap végén
MONTHS = {"1 hónap": 21, "3 hónap": 63, "12 hónap": 252}


def day_result(d, i: int, end: int, side: int, fee: float) -> np.ndarray:
    """Egy belépés eredménye dollárban a GRID minden kötésértékére."""
    e = i + 1
    entry = (d["ao"] if side > 0 else d["bo"])[e]
    if side > 0:
        hi, lo, op, last = d["bh"][e:end], d["bl"][e:end], d["bo"][e:end], d["bc"][end - 1]
        up, dn, opn = hi / entry - 1, lo / entry - 1, op / entry - 1
        fin = last / entry - 1
    else:
        hi, lo, op, last = d["ah"][e:end], d["al"][e:end], d["ao"][e:end], d["ac"][end - 1]
        up, dn, opn = 1 - lo / entry, 1 - hi / entry, 1 - op / entry
        fin = 1 - last / entry
    best, worst = np.maximum.accumulate(up), np.minimum.accumulate(dn)
    out = np.empty(len(GRID))
    for k, n in enumerate(GRID):
        cost = fee * n
        a = int(np.searchsorted(best, (WIN + cost) / n))
        b = int(np.searchsorted(-worst, (LOSS - cost) / n)) if cost < LOSS else 0
        if a >= len(up) and b >= len(up):
            out[k] = fin * n - cost
        elif b <= a:
            level = -(LOSS - cost) / n
            fill = min(level, opn[b]) if b > 0 else level      # résnél a gyertya nyitóárán
            out[k] = fill * n - cost
        else:
            out[k] = WIN
    return out


def _note(when: dict | None, rule: str, t: np.ndarray, i: int) -> None:
    if when is not None:
        when.setdefault(rule, []).append(int(t[i + 1]))


def days_of(sym: str, d: dict, utc: bool, seed: int = 0, repeats: int = 5, when: dict | None = None) -> dict[str, np.ndarray]:
    """Belépési szabály -> (nap, kötésérték) eredménytábla dollárban. A `when` szótárba a belépések ideje kerül."""
    ny = ny_time(d["t"], utc)
    fee = COMMISSION_BP["index" if group(sym) == "index" else "egyeb"] / 1e4
    day, sec = ny // 86400, ny % 86400
    mid = np.log((d["bc"] + d["ac"]) / 2)
    h = ny // 3600
    he = np.flatnonzero(np.r_[h[1:] != h[:-1], True])             # az órák utolsó gyertyái
    hm, hh = mid[he], h[he]
    r = np.diff(hm, prepend=hm[0])
    sig = np.sqrt(np.maximum(np.convolve(r * r, np.ones(120) / 120)[:len(r)], 1e-14))
    sma = np.convolve(hm, np.ones(480) / 480)[:len(hm)]
    m4 = np.r_[np.zeros(4), hm[4:] - hm[:-4]] / (np.r_[1, sig[:-1]] * 2)
    strong = np.where((np.abs(m4) > 2) & (np.arange(len(hm)) > 480), np.sign(m4), 0)
    trend = np.sign(hm - sma)
    rng = np.random.default_rng(seed)
    out = {"véletlen belépés": [], "erős jelzés, trend irányába": [], "erős jelzés, ellene": []}
    u, first = np.unique(day, return_index=True)
    for x, a, z in zip(u, first, np.r_[first[1:], len(day)]):
        lo, hi = a + np.searchsorted(sec[a:z], HOURS[0] * 3600), a + np.searchsorted(sec[a:z], HOURS[1] * 3600)
        if (x + 3) % 7 > 4 or hi - lo < 100:
            continue
        for _ in range(repeats):
            i = int(rng.integers(lo, lo + max(1, (hi - lo) * 2 // 3)))
            _note(when, "véletlen belépés", d["t"], i)
            out["véletlen belépés"].append(day_result(d, i, hi, int(rng.choice((-1, 1))), fee))
        j = np.flatnonzero((he >= lo) & (he < hi - 50) & (strong != 0) & (strong == trend))
        if len(j):
            i, s = int(he[j[0]]), int(strong[j[0]])
            _note(when, "erős jelzés, trend irányába", d["t"], i)
            out["erős jelzés, trend irányába"].append(day_result(d, i, hi, s, fee))
            out["erős jelzés, ellene"].append(day_result(d, i, hi, -s, fee))
    return {k: np.array(v) for k, v in out.items()}


def account(tab: np.ndarray, lever: float, per_year: float, seed: int = 0, n: int = 4000) -> dict:
    """Számla sorsa újramintavett napokból. A kötésérték a mindenkori számla `lever`-szerese; 60 dollár alatt vége."""
    rng = np.random.default_rng(seed)
    eq, ever = np.full(n, START), {}
    p = min(1.0, per_year / 252)
    for t in range(1, 253):
        live = (eq > 60) & (rng.random(n) < p)
        k = np.clip(np.searchsorted(GRID, eq * lever), 0, len(GRID) - 1)
        x = tab[rng.integers(0, len(tab), n), k]          # a rács 11%-os lépésű, a legközelebbi nagyobb kötésérték számít
        eq = np.where(live, np.maximum(eq + x, 0), eq)
        for name, m in MONTHS.items():
            if t == m:
                ever[name] = (round(float(np.median(eq))), round(100 * float((eq <= 60).mean())),
                              round(100 * float((eq > START).mean())))
    return ever


def describe(tab: np.ndarray, per_year: float) -> list[dict]:
    rows = []
    for lv in LEVERS:
        x = tab[:, min(int(np.searchsorted(GRID, START * lv)), len(GRID) - 1)]
        win, loss = x[x > 0], x[x <= 0]
        need = -loss.mean() / (win.mean() - loss.mean()) if len(win) and len(loss) else np.nan
        a = account(tab, lv, per_year)
        rows.append({"attetel": lv, "nyero_nap%": round(100 * len(win) / len(x), 1), "kellene%": round(100 * need, 1),
                     "atlag_nap$": round(float(x.mean()), 2), "t": round(float(x.mean() / x.std() * np.sqrt(len(x))), 1),
                     "celig%": round(100 * float((x >= WIN - 1e-9).mean())), "stopig%": round(100 * float((x <= -LOSS + 1e-9).mean())),
                     "legrosszabb$": round(float(x.min())),
                     **{f"{k}: tipikus$/elfogyott%/pluszban%": v for k, v in a.items()}})
    return rows


def main(folder: Path) -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    data, utc = load(folder), (folder / "utc").exists()
    pooled, L, res = {}, [], {}
    for sym, d in data.items():
        yrs = (d["t"][-1] - d["t"][0]) / 86400 / 365.25
        for rule, tab in days_of(sym, d, utc).items():
            if len(tab) < 30:
                continue
            pooled.setdefault(rule, []).append((tab, len(tab) / yrs / (5 if rule.startswith("vél") else 1)))
            res[f"{sym} | {rule}"] = describe(tab, len(tab) / yrs / (5 if rule.startswith("vél") else 1))
        print(sym, "kész", flush=True)
    for rule, parts in pooled.items():
        res[f"minden piac | {rule}"] = describe(np.concatenate([p[0] for p in parts]), float(np.mean([p[1] for p in parts])))
    for k in sorted(res, key=lambda s: (not s.startswith("minden"), s)):
        L.append(f"=== {k} ===")
        L.append(" | ".join(res[k][0]))
        L += [" | ".join(str(v) for v in r.values()) for r in res[k]]
    txt = "\n".join(L)
    print(txt)
    (folder / "napistop.txt").write_text(txt, encoding="utf-8")
    (folder / "napistop.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
