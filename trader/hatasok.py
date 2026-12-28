"""Ismert, megindokolt hatások egyetlen, előre rögzített szabállyal, paraméterkeresés nélkül.

    python -m trader.hatasok adat\\rovid adat\\piac      # hatasok.txt, konyvek_hatasok.csv (napi hozam, árfolyam nélkül)

Órás adatból: indexek éjszakai és nappali hozama, arany ázsiai órái, jegybanki (Fed) döntés előtti nap.
Napi adatból: részvények és fő devizák egymáshoz képest. Szerveridő = New York + 7 óra."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

from .piacteszt import DAY, Bars, load, stats, vol

FOMC = """
2010-01-27 2010-03-16 2010-04-28 2010-06-23 2010-08-10 2010-09-21 2010-11-03 2010-12-14
2011-01-26 2011-03-15 2011-04-27 2011-06-22 2011-08-09 2011-09-21 2011-11-02 2011-12-13
2012-01-25 2012-03-13 2012-04-25 2012-06-20 2012-08-01 2012-09-13 2012-10-24 2012-12-12
2013-01-30 2013-03-20 2013-05-01 2013-06-19 2013-07-31 2013-09-18 2013-10-30 2013-12-18
2014-01-29 2014-03-19 2014-04-30 2014-06-18 2014-07-30 2014-09-17 2014-10-29 2014-12-17
2015-01-28 2015-03-18 2015-04-29 2015-06-17 2015-07-29 2015-09-17 2015-10-28 2015-12-16
2016-01-27 2016-03-16 2016-04-27 2016-06-15 2016-07-27 2016-09-21 2016-11-02 2016-12-14
2017-02-01 2017-03-15 2017-05-03 2017-06-14 2017-07-26 2017-09-20 2017-11-01 2017-12-13
2018-01-31 2018-03-21 2018-05-02 2018-06-13 2018-08-01 2018-09-26 2018-11-08 2018-12-19
2019-01-30 2019-03-20 2019-05-01 2019-06-19 2019-07-31 2019-09-18 2019-10-30 2019-12-11
2020-01-29 2020-04-29 2020-06-10 2020-07-29 2020-09-16 2020-11-05 2020-12-16
2021-01-27 2021-03-17 2021-04-28 2021-06-16 2021-07-28 2021-09-22 2021-11-03 2021-12-15
2022-01-26 2022-03-16 2022-05-04 2022-06-15 2022-07-27 2022-09-21 2022-11-02 2022-12-14
2023-02-01 2023-03-22 2023-05-03 2023-06-14 2023-07-26 2023-09-20 2023-11-01 2023-12-13
2024-01-31 2024-03-20 2024-05-01 2024-06-12 2024-07-31 2024-09-18 2024-11-07 2024-12-18
2025-01-29 2025-03-19 2025-05-07 2025-06-18 2025-07-30 2025-09-17 2025-10-29 2025-12-10
2026-01-28 2026-03-18 2026-04-29 2026-06-17 2026-07-29 2026-09-16 2026-10-28 2026-12-09
""".split()
US = ("US500", "USTEC", "USTECH100M", "US30", "US2000")
EU = ("DE40", "EUSTX50", "FRA40")


def window(b: Bars, start: int, stop: int, days_back: int = 0, only: set[int] | None = None):
    """Vétel a `start` órakor nyíló gyertya nyitóján, zárás a `stop` órakor nyíló gyertya nyitóján (azonos vagy a
    days_back kereskedési nappal korábbi kezdéssel). Vissza: (zárás napja, nettó hozam)."""
    hour, day = b.t % DAY // 3600, b.t // DAY
    a, z = np.flatnonzero(hour == start), np.flatnonzero(hour == stop)
    if days_back:
        k = np.searchsorted(day[a], day[z]) - 1          # az utolsó kezdés egy korábbi napon
        ok = k >= 0
        i, j = a[np.maximum(k, 0)][ok], z[ok]
        near = day[j] - day[i] <= 4
    else:
        _, p, q = np.intersect1d(day[a], day[z], return_indices=True)
        i, j = a[p], z[q]
        near = np.ones(len(i), bool)
    if only is not None:
        near &= np.isin(day[j], list(only))
    i, j = i[near], j[near]
    r = b.o[j] / b.o[i] - 1 - b.half[i] - b.half[j] + b.swap[0] * (day[j] - day[i])
    gross = b.o[j] / b.o[i] - 1
    return day[j], r, gross


def pool(parts):
    """Naponként egyenlő súllyal a piacok átlaga; (nap, nettó, költség nélküli)."""
    d = np.concatenate([p[0] for p in parts])
    u, inv = np.unique(d, return_inverse=True)
    n = np.bincount(inv)
    return u, np.bincount(inv, np.concatenate([p[1] for p in parts])) / n, np.bincount(inv, np.concatenate([p[2] for p in parts])) / n


def cross(bars: list[Bars], score, flip: dict[str, int] | None = None, every: int = 5):
    """Heti igazítás: a pontszám szerinti felső negyed vétele, alsó negyed eladása, ingadozással fordított súllyal."""
    days = np.unique(np.concatenate([b.t // DAY for b in bars]))
    px, cost = np.full((len(days), len(bars)), np.nan), np.zeros(len(bars))
    op, sw = px.copy(), np.zeros((len(bars), 2))
    for k, b in enumerate(bars):
        ix = np.searchsorted(days, b.t // DAY)
        px[ix, k], op[ix, k], cost[k], sw[k] = b.c, b.o, np.median(b.half), b.swap
    sg = np.array([(flip or {}).get(b.sym, 1) for b in bars])
    last = np.maximum.accumulate(np.where(np.isfinite(px), np.arange(len(days))[:, None], 0), 0)
    fill = np.take_along_axis(px, last, 0)
    lp = np.log(fill) * sg
    s = np.where(np.isfinite(px), score(lp), np.nan)
    v = np.column_stack([vol(np.nan_to_num(fill[:, k], nan=1.0)) for k in range(len(bars))])
    lo, hi = np.nanquantile(s, .25, axis=1, keepdims=True), np.nanquantile(s, .75, axis=1, keepdims=True)
    n = np.maximum(np.isfinite(s).sum(1, keepdims=True), 4)
    w = np.where(s >= hi, 1.0, np.where(s <= lo, -1.0, 0.0)) * 0.01 / np.maximum(v, 0.002) / n * 4 * sg
    w = np.nan_to_num(w)[np.arange(len(days)) // every * every]
    pos = np.r_[np.zeros((1, len(bars))), w[:-1]]                  # zárás után dönt, a következő nyitón köt
    r = np.r_[op[1:] / op[:-1] - 1, np.zeros((1, len(bars)))]
    r = np.where(np.isfinite(r) & (np.abs(r) < 0.6), r, 0.0)
    gross = (pos * r).sum(1)
    turn = np.abs(np.diff(pos, axis=0, prepend=0))
    nights = np.diff(days, append=days[-1])[:, None]
    fee = (turn * cost).sum(1) - (np.where(pos > 0, pos * sw[:, 0], -pos * sw[:, 1]) * nights).sum(1)
    return days, gross - fee, gross


def back(n):
    return lambda lp: lp - np.r_[np.full((n, lp.shape[1]), np.nan), lp[:-n]]


def books(h1: list[Bars], d1: list[Bars]) -> dict[str, tuple]:
    by = {b.sym: b for b in h1}
    us, eu = [by[s] for s in US if s in by], [by[s] for s in EU if s in by]
    fed = {int(np.datetime64(x).astype(int)) for x in FOMC}
    out = {}
    if us:
        out["amerikai indexek éjszaka (zárástól nyitásig)"] = pool([window(b, 23, 16, 1) for b in us])
        out["amerikai indexek nappal (nyitástól zárásig)"] = pool([window(b, 17, 22) for b in us])
        out["amerikai indexek 24 órával a Fed-döntés előtt"] = pool([window(b, 20, 20, 1, fed) for b in us])
    if eu:
        out["európai indexek éjszaka"] = pool([window(b, 19, 10, 1) for b in eu])
        out["európai indexek nappal"] = pool([window(b, 10, 19) for b in eu])
    if "XAUUSD" in by:
        out["arany az ázsiai órákban"] = pool([window(by["XAUUSD"], 2, 10)])
        out["arany nappal"] = pool([window(by["XAUUSD"], 10, 22)])
        out["arany 24 órával a Fed-döntés előtt"] = pool([window(by["XAUUSD"], 20, 20, 1, fed)])
    st = [b for b in d1 if b.cls == "reszveny"]
    if len(st) >= 8:
        out["részvények: heti vesztesek vétele, nyertesek eladása"] = cross(st, lambda lp: -back(5)(lp))
        out["részvények: éves nyertesek vétele, vesztesek eladása"] = cross(st, lambda lp: back(252)(lp) - back(21)(lp), every=21)
    usd = {"EURUSD": 1, "GBPUSD": 1, "AUDUSD": 1, "NZDUSD": 1, "USDJPY": -1, "USDCAD": -1, "USDCHF": -1}
    fx = [b for b in d1 if b.sym in usd]
    if len(fx) >= 6:
        out["devizák: éves erősek vétele, gyengék eladása"] = cross(fx, back(252), usd, 21)
        out["devizák: ötéves olcsók vétele, drágák eladása"] = cross(fx, lambda lp: -back(1260)(lp), usd, 21)
    return out


def main(rovid: Path, piac: Path) -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    b = books(load(rovid, "H1")[0], load(piac, "D1")[0])
    L = [f"{len(b)} hatás; a véletlen kizárásához a sok próba miatt |t| >= 3 kell"]
    for name, (d, net, gross) in b.items():
        cuts = [(d[0], d[-1] + 1)] + [(x, y) for x, y in ((d[0], (d[0] + d[-1]) // 2), ((d[0] + d[-1]) // 2, d[-1] + 1))]
        cells = []
        for lo, hi in cuts:
            m = (d >= lo) & (d < hi) & (net != 0)
            f = lambda x: x[m].mean() / x[m].std() * np.sqrt(m.sum()) if m.sum() > 10 else 0.0
            cells.append(f"{1e4 * gross[m].mean():+6.1f} bp (t {f(gross):+4.1f}) -> nettó {1e4 * net[m].mean():+6.1f} (t {f(net):+4.1f})")
        L.append(f"{name:55s} {np.datetime64(int(d[0]), 'D')}-től, {len(d)} nap | {cells[0]} | 1. fél {cells[1]} | 2. fél {cells[2]}")
    print("\n".join(L))
    (rovid / "hatasok.txt").write_text("\n".join(L), encoding="utf-8")
    days = np.unique(np.concatenate([v[0] for v in b.values()]))
    cols = []
    for d, net, _ in b.values():
        x = np.zeros(len(days))
        x[np.searchsorted(days, d)] = net
        cols.append(x)
    with open(rovid / "konyvek_hatasok.csv", "w", newline="", encoding="utf-8") as h:
        w = csv.writer(h)
        w.writerow(["nap", *b])
        w.writerows([x, *(f"{v:.7f}" for v in row)] for x, row in zip(days.tolist(), np.column_stack(cols)))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
