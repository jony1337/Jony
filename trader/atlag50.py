"""Mozgóátlag-szabály mérése sok piacon (Mind Math Money videó: vétel, ha a napi záró az 50 napos átlag fölött van,
zárás, ha alatta; csak vétel).

    python -m trader.atlag50 adat\\piac        # atlag50.txt és .json ugyanoda

Kötés a következő nap nyitóján, spreaddel és swappal. Az átlaghosszok csak érzékenységvizsgálatra vannak, nem választunk
közülük. "időzítés": a szabály hozama mínusz annyi állandó tartás, amennyit átlagosan a piacon töltött. Ha ez nem pluszos
(t >= 2), a szabály csak kevesebbet tart, de nem találja el jobban, mikor kell."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from .piacteszt import DAY, Bars, load, sma

LENGTHS = (20, 30, 40, 50, 60, 75, 100, 200)


def rule(b: Bars, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(nap, a szabály napi hozama, a tartás napi hozama) nyitótól nyitóig, az átlag bemelegedése után."""
    pos = (b.c > np.nan_to_num(sma(b.c, n), nan=np.inf)).astype(float)
    pos = np.r_[0.0, pos[:-1]]                                       # a tegnapi záró dönt, ma nyitón kötünk
    hold = np.r_[b.o[1:] / b.o[:-1] - 1, 0.0] + b.swap[0] * np.r_[np.diff(b.t) // DAY, 0]
    r = pos * hold - np.abs(np.diff(pos, prepend=0.0)) * b.half
    return (b.t // DAY)[n:-1], r[n:-1], hold[n:-1]


def describe(r: np.ndarray, per_year: float) -> dict:
    eq = np.cumprod(1 + r)
    return {"evi%": round(100 * float(eq[-1] ** (per_year / len(r)) - 1), 1), "visszaeses%": round(100 * float((1 - eq / np.maximum.accumulate(eq)).max())),
            "sharpe": round(float(r.mean() / r.std() * per_year ** 0.5), 2) if r.std() > 0 else 0.0}


def pool(parts: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Napi átlag a piacok között."""
    d, x = (np.concatenate([p[k] for p in parts]) for k in (0, 1))
    _, inv, n = np.unique(d, return_inverse=True, return_counts=True)
    return np.bincount(inv, x) / n


def run(bars: list[Bars]) -> tuple[str, dict]:
    L, js = [], {}
    groups = {"minden piac": bars, **{c: [b for b in bars if b.cls == c] for c in sorted({b.cls for b in bars})}}
    for g, bs in groups.items():
        for n in LENGTHS:
            res = [rule(b, n) for b in bs]
            year = float(np.median([len(d) / ((d[-1] - d[0]) / 365.25) for d, _, _ in res]))
            s, h = pool([(d, r) for d, r, _ in res]), pool([(d, x) for d, _, x in res])
            timing = pool([(d, r - float((r != 0).mean()) * x) for d, r, x in res])
            better = np.mean([describe(r, year)["sharpe"] > describe(x, year)["sharpe"] for _, r, x in res])
            js[f"{g} | {n} nap"] = {"piacok": len(bs), "szabaly": describe(s, year), "tartas": describe(h, year),
                                    "idozites_ev%": round(100 * year * float(timing.mean()), 1),
                                    "idozites_t": round(float(timing.mean() / timing.std() * len(timing) ** 0.5), 1),
                                    "jobb_sharpe_piacok%": round(100 * float(better))}
            L.append(f"{g} | {n} nap | {js[f'{g} | {n} nap']}")
    return "\n".join(L), js


def main(folder: Path) -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    txt, js = run(load(folder, "D1")[0])
    print(txt)
    (folder / "atlag50.txt").write_text(txt, encoding="utf-8")
    (folder / "atlag50.json").write_text(json.dumps(js, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
