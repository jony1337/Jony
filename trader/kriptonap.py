"""Kriptó határidős piacok napi adata a Binance nyilvános archívumából, és négy, a szakirodalomból ismert módszer.

    python -m trader.kriptonap letolt adat/kripto_nap
    python -m trader.kriptonap letolt adat/kripto_uj 2021-01 2025-06    # később indult piacok: független ellenőrzés
    python -m trader.kriptonap teszt  adat/kripto_nap      # kripto.txt, konyvek_kripto.csv

Eredmény (2026-12): a díjkülönbözet a 2021 előtt indult piacokon Sharpe 1,3, a később indultakon -0,1, tehát nem bizonyított.

A piacok köre: minden USDT-s határidős piac, amely 2021 előtt indult, a később megszűntek is, hogy ne csak a
túlélőket lássuk. A szabályok előre rögzítettek, nincs paraméterkeresés. Jelzés a napi záróáron, kötés egy nappal később."""
from __future__ import annotations

import csv
import io
import re
import sys
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .piacteszt import stats

HOST = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
BASE = "data/futures/um/monthly"
LAST = "2026-11"
COST, SPOT_COST = 0.0010, 0.0015              # díj és csúszás kötött értékenként: határidős, illetve azonnali piac
STABLE = ("USDC", "BUSD", "TUSD", "DAI")


def listing(prefix: str, folders: bool) -> list[str]:
    out, token = [], ""
    while True:
        url = f"{HOST}?list-type=2&prefix={prefix}" + ("&delimiter=/" if folders else "") + token
        x = urllib.request.urlopen(url, timeout=60).read().decode()
        pat = r"<CommonPrefixes><Prefix>(.*?)</Prefix>" if folders else r"<Key>([^<]*\.zip)</Key>"
        out += re.findall(pat, x)
        nxt = re.search(r"<NextContinuationToken>(.*?)</NextContinuationToken>", x)
        if not nxt:
            return out
        token = "&continuation-token=" + urllib.request.quote(nxt[1], safe="")


def _table(key: str) -> list[list[str]]:
    for k in range(4):
        try:
            z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(f"{HOST}/{key}", timeout=60).read()))
            return [r for r in csv.reader(io.TextIOWrapper(z.open(z.namelist()[0]))) if r and r[0][:1].isdigit()]
        except urllib.error.HTTPError as e:
            if e.code == 404:                 # a listában szerepel, de már nem tölthető le: hiányzó hónap marad
                print("hiányzik:", key, flush=True)
                return []
            raise
        except Exception:
            if k == 3:
                raise
    return []


def _save(s: str, keys: list[str], out: Path) -> None:
    if (out / f"{s}.npz").exists():
        return
    k = [r for q in sorted(keys) if q[-11:-4] <= LAST for r in _table(q)]
    f = [r for q in sorted(listing(f"{BASE}/fundingRate/{s}/", False)) if q[-11:-4] <= LAST for r in _table(q)]
    if not k or not f:
        return
    d = np.array([int(r[0]) // 86_400_000 for r in k])
    fd = np.array([(int(r[0]) - 1000) // 86_400_000 for r in f])
    np.savez_compressed(out / f"{s}.npz", d=d, c=[float(r[4]) for r in k], q=[float(r[7]) for r in k],
                        fd=fd, fr=[float(r[2]) for r in f])


def download(out: Path, first: str = "2000-01", until: str = "2021-01") -> None:
    """Azok a piacok, amelyek első havi fájlja a [first, until) közé esik."""
    out.mkdir(parents=True, exist_ok=True)
    syms = [p.split("/")[-2] for p in listing(f"{BASE}/fundingRate/", True)]
    syms = [s for s in syms if s.isascii() and s.endswith("USDT") and not s.startswith(STABLE)]
    with ThreadPoolExecutor(48) as ex:
        keys = dict(zip(syms, ex.map(lambda s: listing(f"{BASE}/klines/{s}/1d/", False), syms)))
        keep = [s for s in syms if keys[s] and first <= min(keys[s])[-11:-4] < until]
        print(len(syms), f"piac, ebből {first} és {until} között indult:", len(keep), flush=True)
        list(ex.map(lambda s: _save(s, keys[s], out), keep))
    print("kész", flush=True)


def panel(folder: Path):
    """(napok, piacok, záróár, forgalom, napi finanszírozási díj) közös naptáron; hiányzó nap: nan."""
    files = sorted(folder.glob("*USDT.npz"))
    zs = [np.load(f) for f in files]
    days = np.arange(min(z["d"][0] for z in zs), max(z["d"][-1] for z in zs) + 1)
    c, q, f = (np.full((len(days), len(zs)), np.nan) for _ in range(3))
    for k, z in enumerate(zs):
        c[z["d"] - days[0], k], q[z["d"] - days[0], k] = z["c"], z["q"]
        ok = (z["fd"] >= days[0]) & (z["fd"] <= days[-1])
        f[:, k] = np.bincount(z["fd"][ok] - days[0], z["fr"][ok], len(days))
    q[(q <= 0)] = np.nan                       # megszűnt piac mozdulatlan gyertyája nem ár
    c[np.isnan(q)] = np.nan
    return days, [x.stem for x in files], c, q, np.where(np.isnan(c), 0.0, f)


def lag(x, n):
    return np.r_[np.full((n, *x.shape[1:]), np.nan), x[:-n]]


def rolling(x, n, fn):
    out = np.full(x.shape, np.nan)
    out[n - 1:] = fn(np.lib.stride_tricks.sliding_window_view(x, n, axis=0), axis=-1)
    return out


def weekly(w, days):
    """Csak vasárnapi záráskor igazít."""
    ix = np.maximum.accumulate(np.where((days + 3) % 7 == 6, np.arange(len(days)), 0))
    return w[ix]


def run_weights(w, r, f, cost=COST):
    """w[t] a t. zárás után eldöntött súly; a t+1. zárástól él, tehát a t+2. nap hozama az első. A shortoló kapja a díjat."""
    pos = np.nan_to_num(lag(w, 2))
    pos = np.where(np.isnan(r), 0.0, pos)
    return (pos * np.nan_to_num(r)).sum(1) - (pos * f).sum(1) - np.abs(np.diff(pos, axis=0, prepend=0)).sum(1) * cost


def strategies(days, syms, c, q, f) -> dict[str, np.ndarray]:
    r = c / lag(c, 1) - 1
    r = np.where(np.abs(r) > 3, np.nan, r)
    v = rolling(np.nan_to_num(r), 60, np.std)
    v = np.where(np.isnan(lag(c, 60)), np.nan, np.maximum(v, 0.01))
    # kereskedhető: legalább 60 napos, és a napi forgalom 30 napos átlaga szerint a húsz legnagyobb között van
    turn = np.where(np.isnan(v) | np.isnan(c), -1, np.nan_to_num(rolling(np.nan_to_num(q), 30, np.mean)))
    rank = (-turn).argsort(1).argsort(1)
    live = (rank < 20) & (turn > 0)
    n = np.maximum(live.sum(1, keepdims=True), 1)
    unit = np.where(live, 0.30 / np.sqrt(365) / v, 0) / n
    mom = sum(np.nan_to_num(np.sign(c / lag(c, k) - 1)) for k in (30, 90, 365)) / 3
    out = {"trendkövetés le-fel": run_weights(weekly(unit * mom, days), r, f),
           "trendkövetés csak vétel": run_weights(weekly(unit * np.maximum(mom, 0), days), r, f),
           "sima tartás": run_weights(weekly(unit, days), r, f)}

    def spread(score):
        s = np.where(live & np.isfinite(score), score, np.nan)
        lo, hi = np.nanquantile(s, 0.25, axis=1, keepdims=True), np.nanquantile(s, 0.75, axis=1, keepdims=True)
        side = np.where(s >= hi, 1.0, np.where(s <= lo, -1.0, 0.0))
        return weekly(side * np.where(live, 0.30 / np.sqrt(365) / v, 0) / n * 2, days)
    out["erős vétele, gyenge eladása (4 hét)"] = run_weights(spread(c / lag(c, 28) - 1), r, f)
    fee = rolling(f, 7, np.mean)
    out["magas díjú eladása, alacsony vétele"] = run_weights(spread(-fee), r, f)
    if not {"BTCUSDT", "ETHUSDT"} <= set(syms):
        return out
    # piacsemleges díjbeszedés BTC-n és ETH-n: azonnali vétel + határidős eladás, ha a heti átlagdíj évi 5% felett van
    k = [syms.index("BTCUSDT"), syms.index("ETHUSDT")]
    on = weekly((fee[:, k] * 365 > 0.05).astype(float), days) / 2
    pos = np.nan_to_num(lag(on, 2))
    gross = (pos * f[:, k]).sum(1) - np.abs(np.diff(pos, axis=0, prepend=0)).sum(1) * (COST + SPOT_COST) 
    out["díjbeszedés fedezve (BTC, ETH)"] = gross / 1.5      # a pénz kétharmada azonnali, egyharmada letét
    return out


def main(argv=None) -> None:
    what, folder = (argv or sys.argv[1:])[:2]
    folder = Path(folder)
    if what == "letolt":
        return download(folder, *(argv or sys.argv[1:])[2:4])
    days, syms, c, q, f = panel(folder)
    s = strategies(days, syms, c, q, f)
    a = 60
    lines = [f"{len(syms)} piac (a megszűntek is), {np.datetime64(int(days[a]), 'D')} - {np.datetime64(int(days[-1]), 'D')}"]
    for name, r in s.items():
        for title, lo in (("", days[a]), (" 2023-tól", np.datetime64("2023-01-01").astype(int))):
            m = days >= lo
            x = stats(days[m], r[m])
            eq = np.cumprod(1 + r[m])
            raw = f"nyers évi {100 * (eq[-1] ** (365.25 / m.sum()) - 1):+.1f}%, visszaesés {100 * (1 - (eq / np.maximum.accumulate(eq)).min()):.0f}%"
            lines.append(f"{name + title:52s} Sharpe {x['sharpe']:5.2f} (t {x['t']:4.1f}) | {raw}")
    print("\n".join(lines))
    (folder / "kripto.txt").write_text("\n".join(lines), encoding="utf-8")
    with open(folder / "konyvek_kripto.csv", "w", newline="", encoding="utf-8") as h:
        w = csv.writer(h)
        w.writerow(["nap", *s])
        w.writerows([d, *(f"{x:.7f}" for x in row)] for d, row in zip(days.tolist(), np.column_stack(list(s.values()))))


if __name__ == "__main__":
    main()
