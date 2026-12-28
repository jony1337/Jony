"""Óránkénti hírmutatók a GDELT nyilvános adatbázisból (a világ híroldalai, 15 perces frissítéssel).

    python -m trader.hirek adat/hirek 2016-01 2026-12      # havonta egy fájl, folytatható
    python -m trader.hirek adat/hirek osszefuz hirek.csv   # egy táblázat, óránként egy sor (UTC)

Minden órából az óra elején közzétett 15 perces fájlt olvassuk. Az időbélyeg a GDELT közzétételi ideje, tehát a
sorban lévő szám abban az órában már ismert volt. Cikkszöveg vagy cím nem kerül a táblázatba, csak darabszám és hangulat."""
from __future__ import annotations

import io
import sys
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

BASE = "https://storage.googleapis.com/data.gdeltproject.org/gdeltv2"
WAR = {"RUS", "UKR", "ISR", "IRN", "PSE", "LBN", "SYR", "YEM", "TWN"}
EU = {"EUR", "DEU", "FRA", "ITA", "ESP", "GBR"}
COLS = ("cikk", "hangulat", "konfliktus", "usa_cikk", "usa_hangulat", "usa_konfliktus", "eu_hangulat", "kina_hangulat",
        "haboru_cikk", "haboru_konfliktus", "goldstein")


def features(raw: bytes) -> list[float]:
    """Említésszámmal súlyozott hangulat és a súlyos konfliktusok (GDELT 4. osztály) aránya, régiónként."""
    z = zipfile.ZipFile(io.BytesIO(raw))
    rows = [r.split("\t") for r in z.read(z.namelist()[0]).decode("utf-8", "replace").splitlines()]
    rows = [r for r in rows if len(r) > 53 and r[31] and r[34]]
    if not rows:
        return [np.nan] * len(COLS)
    w = np.array([float(r[31]) for r in rows])
    tone = np.array([float(r[34]) for r in rows])
    gold = np.array([float(r[30] or 0) for r in rows])
    bad = np.array([r[29] == "4" for r in rows], float)
    who = [{r[7][:3], r[17][:3]} for r in rows]
    usa, eu = np.array(["USA" in a for a in who]), np.array([bool(a & EU) for a in who])
    chn, war = np.array(["CHN" in a for a in who]), np.array([bool(a & WAR) for a in who])
    avg = lambda x, m: float((x[m] * w[m]).sum() / w[m].sum()) if m.any() else np.nan
    all_ = np.ones(len(w), bool)
    return [w.sum(), avg(tone, all_), avg(bad, all_), w[usa].sum(), avg(tone, usa), avg(bad, usa), avg(tone, eu), avg(tone, chn),
            w[war].sum(), avg(bad, war), avg(gold, all_)]


def _hour(ts: int) -> list[float]:
    name = np.datetime64(ts, "s").astype(object).strftime("%Y%m%d%H%M%S")
    for _ in range(4):
        try:
            return features(urllib.request.urlopen(f"{BASE}/{name}.export.CSV.zip", timeout=30).read())
        except urllib.error.HTTPError as e:
            if e.code == 404:
                break
        except Exception:
            continue
    return [np.nan] * len(COLS)


def month(args: tuple[str, Path]) -> str:
    m, out = args
    f = out / f"{m}.npz"
    if not f.exists():
        a, z = np.datetime64(m, "s").astype(np.int64), (np.datetime64(m, "M") + 1).astype("datetime64[s]").astype(np.int64)
        ts = np.arange(a, z, 3600)
        with ThreadPoolExecutor(24) as ex:
            x = np.array(list(ex.map(_hour, ts.tolist())))
        np.savez_compressed(f, t=ts, x=x)
    return m


def main() -> None:
    out, first, last = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    out.mkdir(parents=True, exist_ok=True)
    if first == "osszefuz":
        zs = [np.load(f) for f in sorted(out.glob("20*.npz"))]
        t, x = np.concatenate([z["t"] for z in zs]), np.concatenate([z["x"] for z in zs])
        with open(last, "w", encoding="utf-8") as h:
            h.write(",".join(("utc", *COLS)) + "\n")
            for a, r in zip(t.tolist(), x):
                h.write(",".join([str(a), *("" if np.isnan(v) else f"{v:.4g}" for v in r)]) + "\n")
        print(len(t), "óra, hiányzik:", int(np.isnan(x[:, 0]).sum()))
        return
    months = np.arange(np.datetime64(first, "M"), np.datetime64(last, "M") + 1).astype(str)
    with ProcessPoolExecutor(4) as ex:
        for m in ex.map(month, [(m, out) for m in months[::-1]]):
            print(m, flush=True)


if __name__ == "__main__":
    main()
