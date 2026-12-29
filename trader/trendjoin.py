"""A Humbled Trader "Trend Join Long" szabályának ellenőrzése a szerző saját tesztjénél hosszabb időn.

    python -m trader.trendjoin adat\\reszveny_m5        # trendjoin.txt és .json ugyanoda (az 5 perces gyertyákból)

A szabály a szerző blogjáról (humbledtrader.com/blog/claude-codex-ai-premarket-analyst): nyitórés > 3%, ár > 3 $,
relatív forgalom > 1,5, ár a tegnapi csúcs fölött; vétel 10:00 és 15:30 között az aznapi csúcs áttörésekor; stop a
nyitás előtti csúcs alatt 1%-kal vagy a napi mélyponton (amelyik lejjebb van), ez 1R; harmad +1R-nél, harmad +2R-nél,
a többi a 21-es EMA alá zárásig; zárás 15:50 körül. A "videó" változat: nyitórés > 5% és a tegnapi záró a 200 napos átlag fölött.
Eltérések, mert nincs nyitás előtti adatunk: a nyitás előtti csúcs helyett az első 5 perc csúcsa, a nyitás előtti forgalom
helyett az első 5 percé. Naponta és részvényenként egy kötés. Egy gyertyán belül a stop megelőzi a célárat.
Előre rögzített feltétel: átmegy, ha 5 bp költséggel 2025 végéig és 2026-ban is pluszos, a teljes időszak naponként számolt
t-je legalább 2, és jobb annál, mintha ugyanezeket a részvényeket ugyanazon a napon 10:00-kor egyszerűen megvennénk."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from .kereso import day_t
from .kitores import grid, prev_mean

FROM, TO, FLAT = 6, 72, 76                       # rekesz: 10:00, 15:30, 15:50


def ema(x: np.ndarray, n: int = 21) -> np.ndarray:
    out, a = np.empty(len(x)), 2 / (n + 1)
    v = x[0]
    for i, y in enumerate(x):
        v = v if np.isnan(y) else v + a * (y - v)
        out[i] = v
    return out


def one_day(o, h, l, c, e21, floor: float) -> float | None:
    """Egy nap: hozam a névértékre költség nélkül, vagy None, ha nincs belépés. `floor`: a tegnapi csúcs."""
    for j in range(FROM, TO):
        level = max(np.nanmax(h[:j]), floor)
        if h[j] > level:
            break
    else:
        return None
    entry = max(level, o[j])
    stop = min(0.99 * h[0], np.nanmin(l[:j]))
    r = entry - stop
    left, got = 3, 0.0
    if l[j] <= stop:
        return stop / entry - 1
    for i in range(j + 1, FLAT):
        if np.isnan(c[i]):
            continue
        if l[i] <= stop:
            return (got + left * (min(stop, o[i]) - entry)) / 3 / entry
        for k in (1, 2):
            if left == 4 - k and h[i] >= entry + k * r:
                got += max(k * r, o[i] - entry)
                left -= 1
        if left == 1 and c[i] < e21[i]:
            return (got + c[i] - entry) / 3 / entry
    last = c[:FLAT][np.isfinite(c[:FLAT])][-1]
    return (got + left * (last - entry)) / 3 / entry


def trades(g: dict, video: bool = False) -> list[tuple[int, float, float]]:
    """Minden jelölt nap: (nap, a szabály hozama vagy nan, ha nem volt belépés, a 10:00–15:50 tartás hozama), költség nélkül."""
    o, h, l, c, v = (g[k] for k in "ohlcv")
    close = np.array([r[np.isfinite(r)][-1] for r in c])
    top = np.nanmax(h, 1)
    rel = v[:, 0] / prev_mean(v[:, 0])
    flat = c.ravel()
    e = ema(flat).reshape(c.shape)
    out = []
    for i in range(max(15, 200 if video else 0), len(close)):
        gap = o[i, 0] / close[i - 1] - 1
        if not (0.05 if video else 0.03) < gap < 0.4 or o[i, 0] <= 3 or g["day"][i] - g["day"][i - 1] > 7:
            continue
        if (close[i - 1] <= close[i - 200:i].mean()) if video else not rel[i] > 1.5:
            continue
        r = one_day(o[i], h[i], l[i], c[i], e[i], top[i - 1])
        if np.isfinite(o[i, FROM]):
            out.append((int(g["day"][i]), np.nan if r is None else r, c[i, :FLAT][np.isfinite(c[i, :FLAT])][-1] / o[i, FROM] - 1))
    return out


def row(d: np.ndarray, x: np.ndarray) -> dict:
    if len(x) < 10:
        return {"kotes": len(x)}
    win, loss = x[x > 0].sum(), -x[x <= 0].sum()
    m, t, n = day_t(d, x)
    return {"kotes": len(x), "nyero%": round(100 * float((x > 0).mean()), 1), "profit_factor": round(float(win / loss), 2),
            "atlag_bp": round(1e4 * float(x.mean()), 1), "t": round(float(t), 1)}


def run(data: dict[str, dict]) -> tuple[str, dict]:
    L, js = [], {}
    y = lambda s: int(np.datetime64(s, "D").astype(int))
    spans = {"teljes": (0, 10 ** 6), "2025 végéig": (0, y("2026-01-01")), "2026": (y("2026-01-01"), 10 ** 6),
             "a szerző tesztje előtt": (0, y("2026-04-01")), "a szerző tesztje után": (y("2026-06-07"), 10 ** 6)}
    for name, video in (("blog szabálya", False), ("videó szabálya", True)):
        a = np.array([t for s, g in data.items() if s not in ("SPY", "QQQ") for t in trades(g, video)], float).reshape(-1, 3)
        for bp in (0, 5, 10):
            for span, (p, q) in spans.items():
                m = (a[:, 0] >= p) & (a[:, 0] < q)
                for k, col in (("szabály", 1), ("sima vétel 10:00-kor", 2)):
                    key = f"{name} | {bp} bp | {span} | {k}"
                    js[key] = row(a[m & np.isfinite(a[:, col]), 0].astype(int), a[m & np.isfinite(a[:, col]), col] - bp / 1e4)
                    L.append(f"{key} | {js[key]}")
    return "\n".join(L), js


def main(folder: Path) -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    data = {f.stem: g for f in sorted(folder.glob("*.npz")) if len((g := grid(np.load(f)))["day"]) > 100}
    txt, js = run(data)
    txt = f"{len(data)} részvény\n" + txt
    print(txt)
    (folder / "trendjoin.txt").write_text(txt, encoding="utf-8")
    (folder / "trendjoin.json").write_text(json.dumps(js, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
