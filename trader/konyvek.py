"""Az MT5-ös napi módszerek portfólióinak napi hozama egy táblázatba (árfolyam nélkül), hogy más módszerekkel
egy csomagba rakhatók legyenek.

    python -m trader.konyvek adat\\piac       # konyvek_mt5.csv: oszloponként egy piaccsoport és módszer

A szabályok a trader.piacteszt rögzített napi módszerei, költséggel és a mai swappal."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

from .piacteszt import DAILY, book, load, pnl


def table(bars) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    groups = {k: [b for b in bars if b.cls == k] for k in sorted({b.cls for b in bars})}
    groups["szeles"] = [b for b in bars if b.cls not in ("deviza-egzotikus", "reszveny")]
    # piaconként egy-egy arany és ezüst: ugyanazt a fémet több devizában tartani nem szórás
    groups["arany"] = [b for b in bars if b.sym == "XAUUSD"]
    groups["ezust"] = [b for b in bars if b.sym == "XAGUSD"]
    cols = {f"{g}|{name.strip()}": book([(b.t, pnl(b, fn(b))) for b in bs]) for g, bs in groups.items() if bs
            for name, fn in DAILY.items()}
    days = np.unique(np.concatenate([d for d, _ in cols.values()]))
    out = {}
    for k, (d, r) in cols.items():
        x = np.full(len(days), np.nan)
        x[np.searchsorted(days, d)] = r
        out[k] = x
    return days, out


def main(folder: Path) -> None:
    days, cols = table(load(folder, "D1")[0])
    with open(folder / "konyvek_mt5.csv", "w", newline="", encoding="utf-8") as h:
        w = csv.writer(h)
        w.writerow(["nap", *cols])
        for i, d in enumerate(days.tolist()):
            w.writerow([d, *("" if np.isnan(c[i]) else f"{c[i]:.7f}" for c in cols.values())])
    print(len(days), "nap,", len(cols), "módszer")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
