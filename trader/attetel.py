"""Mi lesz 200 000 forintból különböző áttételeknél? Valódi múltbeli árakon, több száz kezdőnapról indítva.

    python -m trader.attetel adat\\rovid     # attetel.txt és attetel.json

Feltevések:
- a bróker 1:100 áttételt ad (uniós lakossági ügyfélnél ez NEM elérhető, ott aranyra 1:20 a felső határ), és
  kényszerzár, ha a számla a letét 50%-a alá esik; a kényszerzárás a gyertya legrosszabb pillanatában is megtörténhet;
- a kötésméret naponta igazodik a számlához, a bróker lépésközére lefelé kerekítve; ha a legkisebb kötés sem fér bele
  a választott áttételbe, nincs kötés;
- spread, stopnál csúszás és éjszakai swap levonva; negatív egyenleg nem lehet.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from .piacteszt import DAY, Bars, load, nights, sma

START = 584.0                                  # 200 000 Ft dollárban (2026. december)
LEVERS = (1, 2, 3, 5, 10, 20, 30, 50, 100)
BROKER, STOP_OUT = 100, 0.5
YEAR = 365 * DAY


def rule(b: Bars, kind: str) -> np.ndarray:
    """0/1: legyen-e vételi pozíció; a gyertya zárásakor ismert adatból, a következő gyertyától él."""
    if kind == "folyamatosan tartva":
        return np.ones(len(b.c))
    day_n = 24
    up = b.c > sma(b.c, 200 * day_n)
    if kind == "csak emelkedő trendben":
        return np.nan_to_num(up).astype(float)
    raise ValueError(kind)


def simulate(b: Bars, on: np.ndarray, lever: float, lot_units: float, starts: np.ndarray, span: int = YEAR,
             cash: float = START) -> dict[str, np.ndarray]:
    """lot_units: a legkisebb kötés mérete az áru egységében (arany: 1 uncia). Minden kezdőnap külön számla."""
    k = len(starts)
    eq, units = np.full(k, cash), np.zeros(k)
    peak, dd, calls = eq.copy(), np.zeros(k), np.zeros(k, int)
    traded = np.zeros(k, bool)
    end = starts + span
    first = int(np.searchsorted(b.t, starts.min()))
    last = int(np.searchsorted(b.t, end.max()))
    nd = np.diff(b.t // DAY, prepend=b.t[0] // DAY)
    ref = b.o[first]
    for i in range(first, min(last, len(b.t))):
        live = (b.t[i] >= starts) & (b.t[i] < end)
        o = b.o[i]
        # napváltás és rés az előző zárótól
        eq += units * (o - ref) + units * o * b.swap[0] * nd[i]
        eq = np.maximum(eq, 0.0)
        w = on[i - 1] if i else 0.0
        newday = nd[i] > 0 or i == first
        want = np.floor(np.where(live, eq, 0.0) * lever * w / o / lot_units) * lot_units
        # naponta igazít; napközben csak akkor köt, ha a szabály ki- vagy bekapcsol
        turn = i > 0 and i > first and on[i - 1] != on[max(i - 2, 0)]
        tgt = np.where(live, want if (newday or turn) else units, 0.0)
        eq -= np.abs(tgt - units) * o * b.half[i]
        units = tgt
        traded |= units > 0
        margin = units * o / BROKER
        worst = eq + units * (b.l[i] - o)
        out = (units > 0) & (worst < STOP_OUT * margin)
        if out.any():
            # a kényszerzár a letét felénél történik, de résnél és gyors esésnél nem jobb a gyertya legrosszabb áránál
            level = np.minimum(STOP_OUT * margin, eq)
            eq = np.where(out, np.maximum(level - units * o * b.half[i] * 2, 0.0), eq)
            calls += out
            units = np.where(out, 0.0, units)
        eq += units * (b.c[i] - o)
        eq = np.maximum(eq, 0.0)
        ref = b.c[i]
        peak = np.maximum(peak, eq)
        dd = np.maximum(dd, 1 - eq / peak)
    return {"veg": eq, "visszaeses": dd, "kenyszer": calls, "kotott": traded}


def table(b: Bars, on: np.ndarray, lot_units: float, ignore_lot: bool = False) -> list[dict]:
    a = int(np.flatnonzero(np.isfinite(sma(b.c, 200 * 24)))[0])
    days = np.unique(b.t[a:] // DAY) * DAY
    days = days[days + YEAR <= b.t[-1]]
    starts = days[::5]
    rows = []
    for lv in LEVERS:
        r = simulate(b, on, lv, 1e-9 if ignore_lot else lot_units, starts)
        e = r["veg"]
        rows.append({"attetel": lv, "kezdes": len(starts), "kotott%": round(100 * r["kotott"].mean()),
                     "atlag": round(float(e.mean())), "tipikus": round(float(np.median(e))),
                     "rossz_10%": round(float(np.quantile(e, 0.1))), "jo_10%": round(float(np.quantile(e, 0.9))),
                     "nullazva%": round(100 * float((e < 0.1 * START).mean())),
                     "felezve%": round(100 * float((e < 0.5 * START).mean())),
                     "duplazva%": round(100 * float((e >= 2 * START).mean())),
                     "tipikus_visszaeses%": round(100 * float(np.median(r["visszaeses"]))),
                     "legnagyobb_visszaeses%": round(100 * float(r["visszaeses"].max()))})
    return rows


def coin_flip(cost_bp: float, move_bp: float, edge_bp: float, trades: int, seed: int = 1, n: int = 20_000) -> list[dict]:
    """Rövid kötések sorozata: kötésenként +-move_bp elmozdulás, edge_bp költség előtti előny, cost_bp költség."""
    rng = np.random.default_rng(seed)
    p = 0.5 + edge_bp / move_bp / 2
    rows = []
    for lv in LEVERS:
        eq = np.full(n, START)
        for _ in range(trades):
            x = np.where(rng.random(n) < p, move_bp, -move_bp) - cost_bp
            eq = np.where(eq > 0.1 * START, eq * np.maximum(1 + lv * x / 1e4, 0), eq)
        rows.append({"attetel": lv, "tipikus": round(float(np.median(eq))), "atlag": round(float(eq.mean())),
                     "nullazva%": round(100 * float((eq <= 0.1 * START).mean())),
                     "duplazva%": round(100 * float((eq >= 2 * START).mean()))})
    return rows


def show(title: str, rows: list[dict]) -> str:
    head = " | ".join(f"{k:>12s}" for k in rows[0])
    return "\n".join([title, head] + [" | ".join(f"{v:>12}" for v in r.values()) for r in rows]) + "\n"


def main(folder: Path) -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    specs = json.loads((folder / "specs.json").read_text())
    bars = {b.sym: b for b in load(folder, "H1")[0]}
    out, txt = {}, []
    for sym in ("XAUUSD", "XAGUSD"):
        if sym not in bars:
            continue
        b, sp = bars[sym], specs[sym]
        lot = sp["contract"] * sp["vol_min"]
        span = f"{np.datetime64(int(b.t[0]), 's')}"[:10] + " - " + f"{np.datetime64(int(b.t[-1]), 's')}"[:10]
        note = f"a legkisebb kötés ma {lot * b.c[-1]:.0f} dollár értékű, ez {lot * b.c[-1] / START:.1f}-szoros áttétel {START:.0f} dollárnál"
        for kind in ("folyamatosan tartva", "csak emelkedő trendben"):
            for ignore in (False, True):
                rows = table(b, rule(b, kind), lot, ignore)
                name = f"{sym}, {kind}, 1 év{', tetszőleges kis kötéssel' if ignore else ''}"
                out[name] = rows
                txt.append(show(f"=== {name} ({span}; {note}) ===", rows))
    for edge in (0.0, 1.0, 2.0):
        rows = coin_flip(1.0, 15.0, edge, 500)
        name = f"napi 2 rövid devizakötés egy évig, költség előtt {edge:.0f} bp előnnyel"
        out[name] = rows
        txt.append(show(f"=== {name} (15 bp elmozdulás, 1 bp költség) ===", rows))
    print("\n".join(txt))
    (folder / "attetel.txt").write_text("\n".join(txt), encoding="utf-8")
    (folder / "attetel.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
