"""Javít-e a hír az árakból számolt előrejelzésen? Előre gördülő tanulás, csak a múltból.

    python -m trader.hirteszt adat\\rovid eredmenyek\\hirek\\hirek.csv.gz      # hirteszt.txt és .json az adat mappájába

Ugyanaz a modell (súlyozott lineáris regresszió, ridge) három változatban: csak ár, ár + hír, ár + fél évvel elcsúsztatott
hír (kontroll: ugyanannyi oszlop, valódi tartalom nélkül). Évente újratanul az addigi összes adatból, a következő évet
jósolja. Csak a legerősebb előrejelzéseknél köt (a tanuló időszak előrejelzéseinek felső ötöde). Kötés a következő
gyertya nyitóján, költséggel és swappal. A hír egy órával később használható, mint ahogy megjelent."""
from __future__ import annotations

import gzip
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from .kereso import day_t
from .piacteszt import DAY, Bars, load, sma

HOLDS = (4, 24)                                 # óra
TOP = 0.2
NY = ZoneInfo("America/New_York")


def to_utc(t: np.ndarray) -> np.ndarray:
    """Szerveridő (New York + 7 óra) -> UTC; naponta egy eltolás elég."""
    d, inv = np.unique(t // DAY, return_inverse=True)
    off = [int(datetime.fromtimestamp(int(x) * DAY + 43200, timezone.utc).replace(tzinfo=NY).utcoffset().total_seconds()) for x in d]
    return t - 7 * 3600 - np.array(off)[inv]


def read_news(path: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    raw = path.read_bytes()
    head, *rows = (gzip.decompress(raw) if path.suffix == ".gz" else raw).decode("utf-8").splitlines()
    x = np.array([[float(v) if v else np.nan for v in r.split(",")] for r in rows])
    return x[:, 0].astype(np.int64), x[:, 1:], head.split(",")[1:]


def news_features(x: np.ndarray) -> np.ndarray:
    """Eltérés az előző 30 nap ugyanezen órájától, és a 24 órás átlag eltérése a 30 napostól, szórásban mérve."""
    x = x.copy()
    x[:, [0, 3, 8]] = np.log(np.maximum(x[:, [0, 3, 8]], 1))
    n, k = x.shape
    last = np.maximum.accumulate(np.where(np.isfinite(x), np.arange(n)[:, None], 0), 0)
    x = np.nan_to_num(np.take_along_axis(x, last, 0))
    out = []
    lagged = np.stack([np.r_[np.full((24 * d, k), np.nan), x[:-24 * d]] for d in range(1, 31)])
    out.append((x - lagged.mean(0)) / np.maximum(lagged.std(0), 1e-6))
    day = np.column_stack([sma(x[:, j], 24) for j in range(k)])
    mon = np.column_stack([sma(x[:, j], 720) for j in range(k)])
    sd = np.sqrt(np.maximum(np.column_stack([sma(np.nan_to_num(day[:, j]) ** 2, 720) for j in range(k)]) - mon ** 2, 1e-9))
    out.append((day - mon) / sd)
    return np.clip(np.concatenate(out, 1), -5, 5)


def price_features(b: Bars) -> tuple[np.ndarray, np.ndarray]:
    lc = np.log(b.c)
    r = np.diff(lc, prepend=lc[0])
    v = np.sqrt(np.maximum(sma(r * r, 120), 1e-14))
    f = [np.r_[np.full(k, np.nan), lc[k:] - lc[:-k]] / (v * math.sqrt(k)) for k in (1, 4, 24, 120, 480)]
    f.append(np.sqrt(sma(r * r, 24)) / v - 1)
    h = b.t % DAY // 3600
    f += [np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)]
    return np.clip(np.column_stack(f), -5, 5), v


def walk(x: np.ndarray, y: np.ndarray, t: np.ndarray, hold: int, lam: float = 3000.0) -> tuple[np.ndarray, np.ndarray]:
    """Előrejelzés és a tanulásból vett küszöb. Az első két év csak tanulás; a tanító és a jósolt rész között `hold` rés."""
    pred, cut = np.full(len(y), np.nan), np.full(len(y), np.nan)
    years = t.astype("datetime64[s]").astype("datetime64[Y]").astype(int)
    ok = np.isfinite(x).all(1)
    for yr in np.unique(years)[2:]:
        first = int(np.argmax(years == yr))
        tr = ok & (np.arange(len(y)) < first - hold - 1) & np.isfinite(y)
        te = ok & (years == yr)
        if tr.sum() < 5000 or not te.any():
            continue
        m, s = x[tr].mean(0), np.maximum(x[tr].std(0), 1e-9)
        a = (x[tr] - m) / s
        w = np.linalg.solve(a.T @ a + lam * np.eye(a.shape[1]), a.T @ (y[tr] - y[tr].mean()))
        pred[te] = (x[te] - m) / s @ w
        cut[te] = np.quantile(np.abs(a @ w), 1 - TOP)
    return pred, cut


def trade(b: Bars, pred: np.ndarray, cut: np.ndarray, hold: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Egyszerre egy pozíció; vissza: (nap, nettó, költség nélküli)."""
    d, net, gross, free = [], [], [], -1
    n = len(b.c)
    for i in np.flatnonzero(np.isfinite(pred) & (np.abs(pred) > cut)).tolist():
        e, x = i + 1, i + 1 + hold
        if i < free or x >= n:
            continue
        s = 1 if pred[i] > 0 else -1
        g = s * (b.o[x] / b.o[e] - 1)
        c = b.half[e] + b.half[x] - (b.swap[0] if s > 0 else b.swap[1]) * (b.t[x] // DAY - b.t[e] // DAY)
        d.append(b.t[e] // DAY), net.append(g - c), gross.append(g)
        free = x
    return np.array(d, np.int64), np.array(net), np.array(gross)


def study(b: Bars, utc: np.ndarray, nt: np.ndarray, nf: np.ndarray) -> dict:
    pf, v = price_features(b)
    ix = np.searchsorted(nt, utc + 3600, side="right") - 2      # a gyertya zárása; a hír legalább egyórás
    good = (ix >= 0) & (ix < len(nt) - 1)
    pick = lambda shift: np.where((good & (ix - shift >= 0))[:, None], nf[np.clip(ix - shift, 0, len(nf) - 1)], np.nan)
    news, fake = pick(0), pick(26 * 7 * 24)
    ok = np.isfinite(news).all(1) & np.isfinite(fake).all(1)     # mindhárom változat pontosan ugyanazokon az órákon
    out = {}
    for hold in HOLDS:
        fut = np.r_[np.log(b.o[hold + 1:] / b.o[1:-hold]), np.full(hold + 1, np.nan)]
        y = np.where(ok, np.clip(fut / (v * math.sqrt(hold)), -4, 4), np.nan)
        for name, x in (("csak ár", pf), ("ár + hír", np.c_[pf, news]), ("ár + elcsúsztatott hír", np.c_[pf, fake]),
                        ("csak hír", news)):
            x = np.where(ok[:, None], x, np.nan)
            p, c = walk(x, y, b.t, hold)
            m = np.isfinite(p) & np.isfinite(y)
            ic = float(np.corrcoef(p[m], y[m])[0, 1]) if m.sum() > 1000 else float("nan")
            out[hold, name] = (ic, *trade(b, p, c, hold))
    return out


def run(bars: list[Bars], news: Path, server_time: bool = True) -> tuple[str, dict]:
    nt, nx, _ = read_news(news)
    nf = news_features(nx)
    res = {b.sym: study(b, to_utc(b.t) if server_time else b.t, nt, nf) for b in bars}
    cls = {b.sym: b.cls for b in bars}
    pools = {"minden piac": list(res), **{f"csoport: {c}": [s for s in res if cls[s] == c] for c in sorted(set(cls.values()))},
             **{s: [s] for s in res}}
    L, js = [], []
    for hold in HOLDS:
        L += [f"=== {hold} órás tartás: IC | bruttó bp | nettó bp (t) | kötés ==="]
        for pool, syms in pools.items():
            cells = []
            for name in ("csak ár", "ár + hír", "ár + elcsúsztatott hír", "csak hír"):
                r = [res[s][hold, name] for s in syms]
                d, net, gr = (np.concatenate([q[k] for q in r]) for k in (1, 2, 3))
                m, tv, n = day_t(d, net)
                ic = float(np.nanmean([q[0] for q in r]))
                g = float(gr.mean()) if len(gr) else 0.0
                cells.append(f"{name}: {ic:+.3f} | {1e4 * g:+6.1f} | {1e4 * m:+6.1f} ({tv:+4.1f}) | {n}")
                js.append({"ora": hold, "piac": pool, "valtozat": name, "ic": ic, "brutto_bp": 1e4 * g, "netto_bp": 1e4 * m, "t": tv, "kotes": n})
            L.append(f"{pool:28s} " + "  ||  ".join(cells))
    return "\n".join(L), js


def main(folder: Path, news: Path) -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    txt, js = run(load(folder, "H1")[0], news)
    print(txt)
    (folder / "hirteszt.txt").write_text(txt, encoding="utf-8")
    (folder / "hirteszt.json").write_text(json.dumps(js, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
