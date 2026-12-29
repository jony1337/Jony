"""Élő próba pénz nélkül: előre leírt napi jelzések hírekből és árakból, utólag kiértékelve.

    python -m trader.naplo arak                    # a piacok eddigi mozgása (a tegnapi nap végéig), döntés előtt
    python -m trader.naplo ir jelzes.json          # {"XAU": {"ar": 54, "hir": 61, "ok": "..."}, ...} -> naplo.csv új sorai
    python -m trader.naplo ertekel                 # ertekeles.txt
    python -m trader.naplo szabaly 2026-12-29      # a napi megállás szabálya papíron, a megadott naptól (napiszabaly.txt)

A szabályok (2026-12-28-án, az első jelzés előtt rögzítve, menet közben nem változnak):
- "ar" és "hir": hány % eséllyel lesz magasabban az ár a kilépéskor; az "ar" a hírek elolvasása előtt készül;
- 55-től vétel, 45-ig shortolás, közte nincs kötés;
- belépés a leírás után legalább 10 perccel kezdődő első egész órában, kilépés 24 óra múlva, pénteken 20:00 UTC-kor;
- összehasonlítás: ugyanez csak árakból ("ar"), és a 20 napos trend iránya ("trend"); a véletlen várható értéke a költség;
- a napok számítanak, nem a kötések: egy nap kötéseinek átlaga egy megfigyelés;
- működik, ha 5 hónap után a "hir" átlaga költség után pluszos, naponként számolt t-értéke legalább 2, és jobb az "ar"-nál
  és a "trend"-nél is; megbukott, ha 3 hónap után veszít és nem jobb az "ar"-nál, vagy 5 hónap után a fenti nem teljesül.

A napi megállás szabálya mellette, teljesen gépiesen (trader/napistop.py jelzése): naponta a nyolc piac közül az elsőként
érkező erős jelzés, trend irányába, 584 dollárral, 1:5 és 1:10 áttétellel, megállás +25 vagy −30 dollárnál, este zárás.
- működik, ha 5 hónap után (legalább 60 jelzéses nap) az átlag pluszos, t legalább 2, és jobb a véletlen belépések 95%-ánál;
- megbukott, ha 3 hónap után mínuszos, a számla 400 dollár alá esik, vagy 5 hónap után a fenti nem teljesül.
Az árak a Binance nyilvános archívumából jönnek (arany, olaj, index: határidős kriptótőzsdei megfelelő)."""
from __future__ import annotations

import csv
import io
import json
import sys
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .kereso import day_t
from .napistop import GRID, days_of
from .oktatok import ny_time

BASE = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision/data"
DAY = 86400
# név: (archívum, szimbólum, teljes költség oda-vissza bp-ban)
MARKETS = {"XAU": ("futures/um", "XAUUSDT", 3), "XAG": ("futures/um", "XAGUSDT", 6), "OLAJ": ("futures/um", "CLUSDT", 6),
           "GAZ": ("futures/um", "NATGASUSDT", 12), "REZ": ("futures/um", "COPPERUSDT", 6), "EUR": ("spot", "EURUSDT", 2),
           "NASDAQ": ("futures/um", "QQQUSDT", 3), "BTC": ("futures/um", "BTCUSDT", 5)}
BUY, SELL = 55, 45
START, WIN, LOSS = 584.0, 25.0, 30.0
LOG = Path("eredmenyek/naplo/naplo.csv")
FIELDS = ("irva_utc", "belepes_utc", "kilepes_utc", "piac", "ar", "hir", "trend", "ok")
CACHE = Path("adat/naplo")


def day_bars(name: str, day: int) -> np.ndarray | None:
    """Egy nap 5 perces gyertyái: idő, nyitó, legmagasabb, legalacsonyabb, záró. None, ha még nincs fent."""
    kind, sym, _ = MARKETS[name]
    d = str(np.datetime64(day, "D"))
    f = CACHE / f"{sym}-{d}.npy"
    if f.exists():
        return np.load(f)
    for k in range(4):
        try:
            raw = urllib.request.urlopen(f"{BASE}/{kind}/daily/klines/{sym}/5m/{sym}-5m-{d}.zip", timeout=30).read()
            break
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            err = e
        except OSError as e:
            err = e
        time.sleep(2 ** k)
    else:
        raise err
    z = zipfile.ZipFile(io.BytesIO(raw))
    rows = [r[:5] for r in csv.reader(io.TextIOWrapper(z.open(z.namelist()[0]))) if r[0].isdigit()]
    x = np.array(rows, float)
    x[:, 0] //= 1_000_000 if x[0, 0] > 1e14 else 1000
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(f, x)
    return x


def bars(name: str, first: int, last: int) -> np.ndarray:
    """A `first`..`last` napok gyertyái, a hiányzó napok nélkül."""
    with ThreadPoolExecutor(8) as ex:
        xs = [x for x in ex.map(lambda d: day_bars(name, d), range(first, last + 1)) if x is not None]
    return np.concatenate(xs) if xs else np.empty((0, 5))


def summary(x: np.ndarray) -> dict:
    """Az utolsó ár és a mozgás 1, 5 és 20 nap alatt, a napi ingadozással együtt (%)."""
    t, c = x[:, 0], x[:, 4]
    at = lambda d: c[max(np.searchsorted(t, t[-1] - d * DAY, side="right") - 1, 0)]
    daily = np.array([at(d) for d in range(20, -1, -1)])
    return {"ar": float(c[-1]), "eddig": int(t[-1]) + 300, **{f"{d}nap": 100 * float(c[-1] / at(d) - 1) for d in (1, 5, 20)},
            "napi_ingadozas": 100 * float(np.diff(np.log(daily)).std()), "20nap_max": float(x[t > t[-1] - 20 * DAY, 2].max()),
            "20nap_min": float(x[t > t[-1] - 20 * DAY, 3].min())}


def window(now: int) -> tuple[int, int]:
    """(belépés, kilépés) UTC másodpercben. Pénteken 20:00-kor zár, hétvégén nincs jelzés."""
    entry = -(-(now + 600) // 3600) * 3600
    wd = (entry // DAY + 3) % 7
    if wd > 4:
        raise SystemExit("hétvégén nincs jelzés")
    out = entry + DAY if wd < 4 else entry // DAY * DAY + 20 * 3600
    if out - entry < 3600:
        raise SystemExit("péntek este már nincs jelzés")
    return entry, out


def iso(t: int) -> str:
    return str(np.datetime64(t, "s"))


def unix(s: str) -> int:
    return int(np.datetime64(s, "s").astype(np.int64))


def read_log(path: Path) -> list[dict]:
    return list(csv.DictReader(path.open(encoding="utf-8"))) if path.exists() else []


def write(signals: dict, trends: dict, now: int, path: Path) -> list[dict]:
    if set(signals) != set(MARKETS):
        raise SystemExit(f"minden piac kell, pontosan ezek: {', '.join(MARKETS)}")
    for m, s in signals.items():
        if not all(isinstance(s[k], int) and 0 <= s[k] <= 100 for k in ("ar", "hir")):
            raise SystemExit(f"{m}: az ar és a hir 0 és 100 közötti egész szám")
    entry, out = window(now)
    old = read_log(path)
    if any(r["belepes_utc"][:10] == iso(entry)[:10] for r in old):
        raise SystemExit("erre a napra már van jelzés; utólag nem módosítható")
    rows = [dict(zip(FIELDS, (iso(now), iso(entry), iso(out), m, s["ar"], s["hir"], trends[m], s.get("ok", "")))) for m, s in signals.items()]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        if not old:
            w.writeheader()
        w.writerows(rows)
    return rows


def side(p: int) -> int:
    return 1 if p >= BUY else -1 if p <= SELL else 0


def path_of(x: np.ndarray, entry: int, out: int) -> np.ndarray | None:
    """A belépés és a kilépés közti gyertyák; None, ha a kilépés ára még nem ismert."""
    if not len(x) or x[-1, 0] < out - 300:
        return None
    p = x[(x[:, 0] >= entry) & (x[:, 0] < out)]
    return p if len(p) and p[0, 0] <= entry + 1800 else None


def day_rule(p: np.ndarray, s: int, lever: float, cost: float) -> float:
    """János szabálya egy kötésre: megállás +25 $-nál vagy −30 $-nál; ha egy gyertyán belül mindkettő, a rosszabb számít."""
    o, size = p[0, 1], START * lever
    fee = size * cost
    worst = size * s * (p[:, 3 if s > 0 else 2] / o - 1) - fee
    best = size * s * (p[:, 2 if s > 0 else 3] / o - 1) - fee
    for w, b in zip(worst, best):
        if w <= -LOSS:
            return -LOSS
        if b >= WIN:
            return WIN
    return float(size * s * (p[-1, 4] / o - 1) - fee)


def evaluate(rows: list[dict], get) -> str:
    """`get(piac, első nap, utolsó nap)` adja a gyertyákat."""
    res = {k: [] for k in ("hir", "ar", "trend")}
    best: dict[int, tuple] = {}
    waiting, days = 0, set()
    for r in rows:
        m, e, x = r["piac"], unix(r["belepes_utc"]), unix(r["kilepes_utc"])
        p = path_of(get(m, e // DAY, (x - 1) // DAY), e, x)
        if p is None:
            waiting += 1
            continue
        days.add(e // DAY)
        cost, move = MARKETS[m][2] / 1e4, p[-1, 4] / p[0, 1] - 1
        for k in res:
            s = int(r[k]) if k == "trend" else side(int(r[k]))
            if s:
                res[k].append((e // DAY, s * move - cost, s * move > 0))
        conf = abs(int(r["hir"]) - 50)
        if side(int(r["hir"])) and conf > best.get(e // DAY, (0,))[0]:
            best[e // DAY] = (conf, p, side(int(r["hir"])), cost)
    L = [f"Lezárt napok: {len(days)}, még nyitott jelzés: {waiting}", "", "változat | kötés | jó irány | nettó átlag bp | t (naponként)"]
    for k, name in (("hir", "hír + ár"), ("ar", "csak ár"), ("trend", "20 napos trend")):
        if not res[k]:
            L.append(f"{name} | 0")
            continue
        d, net, ok = (np.array(v) for v in zip(*res[k]))
        m, tv, _ = day_t(d, net)
        L.append(f"{name} | {len(d)} | {100 * ok.mean():.0f}% | {1e4 * m:+.1f} | {tv:+.1f}")
    L += ["", f"A nap legerősebb hír + ár jelzése, megállás +{WIN:.0f} $ / −{LOSS:.0f} $, 584 $-os számla:"]
    for lever in (5, 10, 100):
        g = np.array([day_rule(p, s, lever, c) for _, p, s, c in best.values()])
        L.append(f"1:{lever} | {len(g)} nap | összesen {g.sum():+.0f} $ | nyerő nap {100 * (g > 0).mean():.0f}%" if len(g) else f"1:{lever} | 0 nap")
    return "\n".join(L)


def quotes(x: np.ndarray, cost: float) -> dict:
    """Bid/ask gyertyák a teljes költségből, hétvége nélkül (New York-i nap szerint)."""
    x = x[(ny_time(x[:, 0].astype(np.int64), True) // DAY + 3) % 7 < 5]
    d = {"t": x[:, 0].astype(np.int64)}
    for k, c in zip("ohlc", x[:, 1:].T):
        d["b" + k], d["a" + k] = c * (1 - cost / 2), c * (1 + cost / 2)
    return d


def stop_rule(data: dict[str, np.ndarray], since: int, repeats: int = 200) -> str:
    """A nap első erős jelzése az összes piacból, és ugyanazokon a napokon, ugyanazon a piacon véletlen belépések."""
    first: dict[int, tuple] = {}
    rand: dict[tuple, np.ndarray] = {}
    for m, x in data.items():
        when: dict[str, list] = {}
        out = days_of(m, quotes(x, MARKETS[m][2] / 1e4), True, repeats=repeats, when=when)
        for t, row in zip(when.get("erős jelzés, trend irányába", []), out["erős jelzés, trend irányába"]):
            if t >= since and t < first.get(t // DAY, (np.inf,))[0]:
                first[t // DAY] = (t, m, row)
        days = np.array(when.get("véletlen belépés", []))[::repeats] // DAY
        for i, d in enumerate(days.tolist()):
            rand[m, d] = out["véletlen belépés"][i * repeats:(i + 1) * repeats]
    if not first:
        return "még nem volt erős jelzés"
    L = [f"{len(first)} jelzéses nap", "áttétel | nyerő nap | átlag/nap | t | összesen | véletlen tipikus | jobb a véletlenek ennyi %-ánál"]
    for lever in (5, 10, 100):
        k = int(np.searchsorted(GRID, START * lever))
        g = np.array([v[2][k] for v in first.values()])
        r = np.sum([rand[v[1], d][:, k] for d, v in first.items()], 0)
        t = g.mean() / g.std(ddof=1) * np.sqrt(len(g)) if len(g) > 1 and g.std() > 0 else 0.0
        L.append(f"1:{lever} | {100 * (g > 0).mean():.0f}% | {g.mean():+.2f} $ | {t:+.1f} | {g.sum():+.0f} $ | {np.median(r):+.0f} $ | {100 * (r < g.sum()).mean():.0f}%")
    return "\n".join(L)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    cmd, now = sys.argv[1], int(time.time())
    if cmd == "ertekel":
        txt = evaluate(read_log(LOG), bars)
        print(txt)
        LOG.with_name("ertekeles.txt").write_text(txt + "\n", encoding="utf-8")
        return
    if cmd == "szabaly":
        since = unix(sys.argv[2]) // DAY
        txt = f"{sys.argv[2]} óta: " + stop_rule({m: bars(m, since - 45, now // DAY - 1) for m in MARKETS}, since * DAY)
        print(txt)
        LOG.with_name("napiszabaly.txt").write_text(txt + "\n", encoding="utf-8")
        return
    s = {m: summary(bars(m, now // DAY - 22, now // DAY - 1)) for m in MARKETS}
    stale = [m for m, v in s.items() if v["eddig"] < now // DAY * DAY]
    if stale:
        raise SystemExit(f"nem friss az adat ({', '.join(stale)}), ma nem születhet jelzés")
    if cmd == "arak":
        for m, v in s.items():
            print(f"{m:7s} {v['ar']:>10.5g} ({iso(v['eddig'])} UTC) | 1 nap {v['1nap']:+.2f}% | 5 nap {v['5nap']:+.2f}% | 20 nap {v['20nap']:+.2f}% | "
                  f"napi ingadozás {v['napi_ingadozas']:.2f}% | 20 napos sáv {v['20nap_min']:.5g}–{v['20nap_max']:.5g}")
    elif cmd == "ir":
        sig = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
        for r in write(sig, {m: 1 if v["20nap"] > 0 else -1 for m, v in s.items()}, now, LOG):
            print(r)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
