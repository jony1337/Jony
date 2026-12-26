"""Nyilvános másodperces adat a Binance hivatalos archívumából, ugyanabba az 5 másodperces formába, mint a trader.hullam.

    python -m trader.nyilvanos adat/binance
    python -m trader.nyilvanos adat/perces perces      # hosszabb múlt perces gyertyákból, feltételezett spreaddel

Határidős kötésekből: a vevő által kezdeményezett kötés az ask, az eladó által kezdeményezett a bid ára.
Ez NEM az MT5-bróker ára: a spread, a kereskedési idő és a díj is eltér, a hullámok alakjához viszont valódi piac."""
from __future__ import annotations

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .hullam import to_bars

BASE = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/data/futures/um/monthly/aggTrades"
MONTHS = {"XAUUSDT": [f"2026-{m:02d}" for m in range(1, 12)], "XAGUSDT": [f"2026-{m:02d}" for m in range(1, 12)],
          "BTCUSDT": ["2026-09", "2026-10", "2026-11"]}


def quotes(ms, price, seller) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """seller: az eladó kezdeményezte a kötést (bid). A hiányzó oldalt az utolsó ismert ár adja, keresztezés nélkül."""
    def last(mask):
        i = np.maximum.accumulate(np.where(mask, np.arange(len(price)), -1))
        return np.where(i >= 0, price[i], np.nan)
    bid, ask = last(seller), last(~seller)
    ok = np.isfinite(bid) & np.isfinite(ask)
    bid = np.where(~seller & (bid > price), price, bid)
    ask = np.where(seller & (ask < price), price, ask)
    return ms[ok], bid[ok], ask[ok]


SPOT = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/data/spot/monthly/klines"
MINUTES = {"PAXGUSDT": 1.5e-4, "EURUSDT": 0.6e-4, "BTCUSDT": 1.0e-4}      # feltételezett teljes spread


def minutes(out: Path) -> None:
    """2020 szeptemberétől: arany (PAXG token), euró és bitcoin perces gyertyái, egy-egy fájlba."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "utc").touch()
    months = [f"{y}-{m:02d}" for y in range(2020, 2027) for m in range(1, 13) if "2020-09" <= f"{y}-{m:02d}" <= "2026-11"]
    for sym, spread in MINUTES.items():
        if (out / f"{sym}.perc.npz").exists():
            continue
        parts = []
        for mo in months:
            with urllib.request.urlopen(f"{SPOT}/{sym}/1m/{sym}-1m-{mo}.zip") as r:
                a = zipfile.ZipFile(io.BytesIO(r.read()))
            x = pd.read_csv(a.open(a.namelist()[0]), header=None, usecols=range(6)).to_numpy(float)
            t = x[:, 0].astype(np.int64)
            t = np.where(t > 10**14, t // 1_000_000, t // 1000)
            keep = x[:, 5] > 0                          # kötés nélküli perc nem gyertya
            parts.append((t[keep], x[keep, 1:5]))
        t, p = np.concatenate([q[0] for q in parts]), np.concatenate([q[1] for q in parts])
        d = {"t": t}
        for side, f in (("b", 1 - spread / 2), ("a", 1 + spread / 2)):
            d |= {side + k: p[:, i] * f for i, k in enumerate("ohlc")}
        np.savez_compressed(out / f"{sym}.perc.npz", **d)
        print(sym, len(t), "perc", flush=True)


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "utc").touch()
    for sym, months in MONTHS.items():
        for mo in months:
            f = out / f"{sym}.{mo.replace('-', '')}.npz"
            if f.exists():
                continue
            z = out / "tmp.zip"
            urllib.request.urlretrieve(f"{BASE}/{sym}/{sym}-aggTrades-{mo}.zip", z)
            parts = []
            with zipfile.ZipFile(z) as a, a.open(a.namelist()[0]) as h:
                for c in pd.read_csv(h, usecols=[1, 5, 6], header=0, names=["i", "p", "q", "a", "b", "t", "m"],
                                     chunksize=4_000_000):
                    m = c["m"].to_numpy()
                    m = m if m.dtype == bool else np.char.lower(m.astype(str)) == "true"
                    parts.append(to_bars(*quotes(c["t"].to_numpy(np.int64), c["p"].to_numpy(float), m)))
            np.savez_compressed(f, **{k: np.concatenate([p[k] for p in parts]) for k in parts[0]})
            z.unlink()
            print(f.name, sum(len(p["t"]) for p in parts), "gyertya", flush=True)


if __name__ == "__main__":
    (minutes if sys.argv[2:] == ["perces"] else main)(Path(sys.argv[1]))
