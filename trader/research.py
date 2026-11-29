"""Stratégiakutatás: gyors, vektorizált backtest long ÉS short iránnyal, valósághű költségekkel.

Futtatás (a letöltött MT5 CSV-ken):
    python -m trader.research adat\\H1 --specs adat\\H1\\specs.json
    python -m trader.research adat\\M1 --scalp

Szabályok, hogy az eredmény őszinte legyen:
- a döntés a t. gyertya ZÁRÓÁRÁBÓL születik, a kötés a t+1. gyertya NYITÓÁRÁN történik;
- minden pozícióváltás fizeti a fél spreadet (a gyertyához tartozó valódi MT5 spreadből) + jutalékot;
- a tartott pozíció fizeti/kapja a swapot (ha a specs.json megadja, pontban);
- paramétert csak az adatsor első részén (tanuló szakasz) választunk, és a hátralévő,
  „sosem látott” részen mérjük – csak ez a szám számít.

Ez a modul nem köt, csak számol.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

from .data.csv_feed import load_csv

YEAR_DAYS = 365.25


# ---------------------------------------------------------------- adat
@dataclass
class Series:
    symbol: str
    t: np.ndarray        # unix másodperc
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray
    spread: np.ndarray   # árban

    @property
    def years(self) -> float:
        return max((self.t[-1] - self.t[0]) / 86400 / YEAR_DAYS, 1e-9)

    @property
    def bars_per_year(self) -> float:
        return len(self.t) / self.years

    def slice(self, a: int, b: int) -> "Series":
        return Series(self.symbol, *(x[a:b] for x in (self.t, self.o, self.h, self.l, self.c, self.spread)))


def load_series(path: Path) -> Series:
    bars = load_csv(path)
    arr = lambda f: np.array([f(b) for b in bars], dtype=float)  # noqa: E731
    s = Series(bars[0].symbol, arr(lambda b: b.time.timestamp()), arr(lambda b: b.open), arr(lambda b: b.high),
               arr(lambda b: b.low), arr(lambda b: b.close), arr(lambda b: b.spread))
    if not s.spread.any():
        # nincs spread az adatban: konzervatív becslés, 1 bázispont
        s.spread = s.c * 1e-4
    return s


# ---------------------------------------------------------------- indikátorok
def ema(x: np.ndarray, n: int) -> np.ndarray:
    a, out = 2 / (n + 1), np.empty_like(x)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = a * x[i] + (1 - a) * out[i - 1]
    return out


def rolling_max(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full_like(x, np.nan)
    if len(x) >= n:
        w = np.lib.stride_tricks.sliding_window_view(x, n)
        out[n - 1:] = w.max(axis=1)
    return out


def rolling_min(x: np.ndarray, n: int) -> np.ndarray:
    return -rolling_max(-x, n)


def realized_vol(c: np.ndarray, n: int) -> np.ndarray:
    """Gyertyánkénti log-hozam szórása az utolsó n gyertyán (a t. gyertyáig bezárólag)."""
    r = np.diff(np.log(c), prepend=np.log(c[0]))
    out = np.full_like(c, np.nan)
    if len(c) > n:
        w = np.lib.stride_tricks.sliding_window_view(r, n)
        out[n - 1:] = w.std(axis=1, ddof=1)
    return out


# ---------------------------------------------------------------- stratégiák: irány -1/0/+1 a t. záráskor
def sig_ema_trend(s: Series, fast: int, slow: int) -> np.ndarray:
    """Trendkövető: long, ha a gyors EMA a lassú fölött, short, ha alatta."""
    f, sl = ema(s.c, fast), ema(s.c, slow)
    d = np.sign(f - sl)
    d[:slow] = 0
    return d


def sig_breakout(s: Series, entry: int, exit_: int) -> np.ndarray:
    """Kitörés (Donchian): long új `entry`-napos csúcson, short új mélyponton;
    kiszáll, ha az ár az `exit_`-gyertyás ellentétes szélsőt átlépi."""
    hi, lo = rolling_max(s.h, entry), rolling_min(s.l, entry)
    xhi, xlo = rolling_max(s.h, exit_), rolling_min(s.l, exit_)
    d, pos = np.zeros_like(s.c), 0.0
    for i in range(entry, len(s.c)):
        c = s.c[i]
        if pos > 0 and c <= xlo[i - 1]:
            pos = 0.0
        elif pos < 0 and c >= xhi[i - 1]:
            pos = 0.0
        if pos <= 0 and c > hi[i - 1]:
            pos = 1.0
        elif pos >= 0 and c < lo[i - 1]:
            pos = -1.0
        d[i] = pos
    return d


def sig_scalp(s: Series, lookback: int, z: float, hold: int, fade: bool) -> np.ndarray:
    """Skalpolás percesen: ha az utolsó `lookback` gyertya mozgása > z·szórás, beszáll
    (fade=True: ellene, fade=False: vele) és `hold` gyertyáig tartja."""
    move = np.log(s.c) - np.log(np.roll(s.c, lookback))
    sd = realized_vol(s.c, 240) * math.sqrt(lookback)
    d, pos, left = np.zeros_like(s.c), 0.0, 0
    for i in range(max(240, lookback), len(s.c)):
        if left > 0:
            left -= 1
            if left == 0:
                pos = 0.0
        if pos == 0 and sd[i] > 0 and abs(move[i]) > z * sd[i]:
            pos = -np.sign(move[i]) if fade else np.sign(move[i])
            left = hold
        d[i] = pos
    return d


def sig_trend_filter_long(s: Series, n: int) -> np.ndarray:
    """Csak long: tartja, amíg a záróár az n-gyertyás mozgóátlag fölött van, alatta kiszáll."""
    c = s.c
    ma = np.full_like(c, np.nan)
    if len(c) >= n:
        ma[n - 1:] = np.convolve(c, np.ones(n) / n, mode="valid")
    d = np.where(c > ma, 1.0, 0.0)
    d[:n] = 0
    return d


PORTFOLIO = (sig_trend_filter_long, {"n": [50, 100, 200]})

STRATEGIES = {
    "ema_trend": (sig_ema_trend, {"fast": [10, 20, 50], "slow": [50, 100, 200]}),
    "breakout": (sig_breakout, {"entry": [20, 55, 100], "exit_": [10, 20, 50]}),
}
SCALP = (sig_scalp, {"lookback": [1, 5, 15], "z": [1.5, 2.5], "hold": [1, 5, 15], "fade": [True, False]})


def _valid(name: str, p: dict) -> bool:
    if name == "ema_trend":
        return p["fast"] < p["slow"]
    if name == "breakout":
        return p["exit_"] < p["entry"]
    return True


# ---------------------------------------------------------------- szimuláció
@dataclass
class Result:
    ret: np.ndarray          # gyertyánkénti nettó hozam (a tőke arányában)
    gross: np.ndarray
    cost: float              # összes költség a tőke arányában
    trades: int
    exposure: float          # az idő hány %-ában volt pozíció
    bpy: float               # gyertya / év
    years: float
    t: np.ndarray | None = None  # a hozamokhoz tartozó időpontok

    @property
    def cagr(self) -> float:
        eq = np.prod(1 + self.ret)
        return eq ** (1 / self.years) - 1 if eq > 0 else -1.0

    @property
    def vol(self) -> float:
        return float(self.ret.std(ddof=1) * math.sqrt(self.bpy)) if len(self.ret) > 1 else 0.0

    @property
    def sharpe(self) -> float:
        sd = self.ret.std(ddof=1)
        return float(self.ret.mean() / sd * math.sqrt(self.bpy)) if sd > 0 else 0.0

    @property
    def max_dd(self) -> float:
        eq = np.cumprod(1 + self.ret)
        return float(1 - (eq / np.maximum.accumulate(eq)).min()) if len(eq) else 0.0

    @property
    def gross_total(self) -> float:
        return float(np.prod(1 + self.gross) - 1)

    @property
    def net_total(self) -> float:
        return float(np.prod(1 + self.ret) - 1)


def simulate(s: Series, direction: np.ndarray, target_vol: float = 0.10, max_lev: float = 3.0,
             vol_n: int = 100, commission_bps: float = 0.0, swap: tuple[float, float] = (0.0, 0.0),
             vol_sizing: bool = True, a: int = 0, b: int | None = None) -> Result:
    """direction[t] a t. záráskor hozott döntés; a pozíció a t+1. nyitáskor nyílik és a t+2. nyitásig tart.

    Méretezés: a tőkeáttétet úgy állítjuk, hogy a pozíció éves volatilitása ~target_vol legyen
    (max. max_lev-szeres névérték). swap: (long, short) a névérték arányában naponta (pozitív = kapjuk).
    a, b: csak az [a, b) gyertyák hozamát mérjük (a jelzés és a méretezés a teljes múltat látja)."""
    n = len(s.c)
    bpy = s.bars_per_year
    if vol_sizing:
        rv = realized_vol(s.c, vol_n) * math.sqrt(bpy)
        lev = np.where(rv > 0, np.minimum(target_vol / np.where(rv > 0, rv, 1), max_lev), 0.0)
        lev = np.nan_to_num(lev)
    else:
        lev = np.ones(n)
    want = direction * lev                       # kívánt tőkeáttét a t. zárás után
    held = np.zeros(n)                           # held[i]: a pozíció az i. nyitástól az i+1. nyitásig
    held[1:] = want[:-1]
    # a méretezést csak irányváltáskor / beszálláskor igazítjuk, hogy ne fizessünk folyton spreadet
    for i in range(2, n):
        if np.sign(held[i]) == np.sign(held[i - 1]) and held[i] != 0:
            held[i] = held[i - 1]
    r_oo = np.zeros(n)
    r_oo[:-1] = s.o[1:] / s.o[:-1] - 1           # i. nyitástól i+1. nyitásig
    gross = held * r_oo
    half_spread = 0.5 * s.spread / s.o
    turnover = np.abs(np.diff(held, prepend=0.0))
    cost = turnover * (half_spread + commission_bps / 1e4)
    days = np.diff(s.t, append=s.t[-1]) / 86400
    sw = np.where(held > 0, held * swap[0], -held * swap[1]) * days
    net = gross - cost + sw
    b = min(n - 1, b if b is not None else n - 1)
    sl = slice(a, b)
    entries = (np.sign(held) != np.sign(np.roll(held, 1))) & (held != 0)
    entries[0] = held[0] != 0
    years = max((s.t[b] - s.t[a]) / 86400 / YEAR_DAYS, 1e-9)
    return Result(net[sl], gross[sl], float(cost[sl].sum() - np.minimum(sw[sl], 0).sum()),
                  int(np.count_nonzero(entries[sl])), float(np.mean(held[sl] != 0)), bpy, years, s.t[sl])


def swap_rates(spec: dict | None, price: float) -> tuple[float, float]:
    """MT5 swap (pont/lot/nap, swap_mode=1) → a névérték arányában naponta. Más módot nem becslünk."""
    if not spec or spec.get("swap_mode") != 1 or not spec.get("point"):
        return 0.0, 0.0
    pt = float(spec["point"])
    return float(spec.get("swap_long", 0)) * pt / price, float(spec.get("swap_short", 0)) * pt / price


# ---------------------------------------------------------------- értékelés: tanuló + ellenőrző szakasz
def split_time(series: list[Series], split: float) -> float:
    """Közös határidőpont minden szimbólumnak: a teljes időtáv `split` aránya."""
    t0, t1 = min(x.t[0] for x in series), max(x.t[-1] for x in series)
    return t0 + split * (t1 - t0)


def cut(s: Series, tc: float) -> int:
    return int(np.searchsorted(s.t, tc))


def grid(params: dict[str, list]):
    keys = list(params)
    for vals in product(*(params[k] for k in keys)):
        yield dict(zip(keys, vals))


def evaluate(series: list[Series], name: str, fn, params: dict, specs: dict, split: float = 0.6,
             **sim_kw) -> dict:
    """Paraméterválasztás a tanuló szakaszon (a portfólió Sharpe-ja alapján), mérés az ellenőrzőn."""
    tc = split_time(series, split)

    def portfolio(part: str, p: dict) -> Result:
        res = []
        for s in series:
            k = cut(s, tc)
            if (part == "train" and k < 2) or (part == "test" and k > len(s.c) - 2):
                continue  # ebben a szakaszban nincs adata
            # a jelzéshez a teljes múlt látható, de csak az adott szakasz hozamát mérjük
            a, b = (0, k) if part == "train" else (k, None)
            res.append(simulate(s, fn(s, **p), swap=swap_rates(specs.get(s.symbol), float(np.median(s.c))),
                                a=a, b=b, **sim_kw))
        return combine(res)

    scored = [(portfolio("train", p).sharpe, p) for p in grid(params) if _valid(name, p)]
    scored.sort(key=lambda x: -x[0])
    best = scored[0][1]
    test_all = [(p, portfolio("test", p)) for _, p in scored]
    return {"name": name, "best": best, "train": portfolio("train", best), "test": portfolio("test", best),
            "test_all": test_all,
            "per_symbol": {s.symbol: _single_test(s, fn, best, specs, cut(s, tc), **sim_kw)
                           for s in series if cut(s, tc) < len(s.c) - 2}}


def _single_test(s: Series, fn, p, specs, k, **kw) -> Result:
    return simulate(s, fn(s, **p), swap=swap_rates(specs.get(s.symbol), float(np.median(s.c))), a=k, **kw)


def combine(results: list[Result]) -> Result:
    """Egyenlő kockázatú portfólió: az egyes szimbólumok hozamának átlaga (közös hossz a végéről)."""
    if len(results) == 1:
        return results[0]
    # időbélyeg szerint igazítva; ahol egy szimbólum nem kereskedik, ott a szelete 0 hozamú
    t = np.unique(np.concatenate([r.t for r in results]))
    ret, gross = np.zeros(len(t)), np.zeros(len(t))
    for r in results:
        idx = np.searchsorted(t, r.t)
        ret[idx] += r.ret / len(results)
        gross[idx] += r.gross / len(results)
    yrs = max((t[-1] - t[0]) / 86400 / YEAR_DAYS, 1e-9)
    return Result(ret, gross, float(np.mean([r.cost for r in results])), sum(r.trades for r in results),
                  float(np.mean([r.exposure for r in results])), len(t) / yrs, yrs, t)


# ---------------------------------------------------------------- jelentés
def fmt(r: Result) -> str:
    return (f"éves hozam {r.cagr:+7.2%} | Sharpe {r.sharpe:5.2f} | max. visszaesés {r.max_dd:6.2%} | "
            f"költség előtt {r.gross_total:+7.2%} → után {r.net_total:+7.2%} | kötések {r.trades:5d} | "
            f"pozícióban {r.exposure:4.0%}")


def report(ev: dict, series: list[Series], split: float) -> str:
    tc = split_time(series, split)
    t0, t1 = min(x.t[0] for x in series), max(x.t[-1] for x in series)
    from datetime import datetime, timezone
    d = lambda x: datetime.fromtimestamp(x, timezone.utc).strftime("%Y-%m-%d")  # noqa: E731
    pos_oos = sum(1 for _, r in ev["test_all"] if r.sharpe > 0)
    lines = [f"\n=== {ev['name']} | legjobb paraméter a tanuló szakaszon: {ev['best']} ===",
             f"  tanuló   ({d(t0)} – {d(tc)}): {fmt(ev['train'])}",
             f"  ELLENŐRZŐ({d(tc)} – {d(t1)}): {fmt(ev['test'])}",
             f"  az összes paraméterből {pos_oos}/{len(ev['test_all'])} pozitív az ellenőrző szakaszon"]
    for sym, r in ev["per_symbol"].items():
        lines.append(f"    {sym:10s} {fmt(r)}")
    return "\n".join(lines)


def buy_hold(series: list[Series], split: float) -> str:
    out = ["\n=== összehasonlítás: sima tartás (long, 1x, az ellenőrző szakaszon) ==="]
    tc = split_time(series, split)
    for s in series:
        k = cut(s, tc)
        if k > len(s.c) - 2:
            continue
        r = simulate(s, np.ones(len(s.c)), vol_sizing=False, a=k)
        out.append(f"    {s.symbol:10s} {fmt(r)}")
    return "\n".join(out)


def scalp_diagnostic(series: list[Series]) -> str:
    out = ["\n=== mennyit mozog az ár vs. mennyibe kerül egy kötés (perces adat) ==="]
    for s in series:
        sp = float(np.median(s.spread / s.c)) * 1e4
        row = [f"    {s.symbol:10s} spread (medián) {sp:5.2f} bp |"]
        for h in (1, 5, 15, 60):
            mv = float(np.median(np.abs(s.c[h:] / s.c[:-h] - 1))) * 1e4
            row.append(f" {h:>2}p mozgás {mv:5.2f} bp")
        out.append("".join(row))
    out.append("    (bp = bázispont = 0,01%. Ha a jellemző mozgás alig nagyobb a spreadnél, a gyors kötések nyeresége elfogy.)")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trader.research", description=__doc__.split("\n")[0])
    ap.add_argument("inputs", nargs="+", help="CSV fájlok vagy mappák (a mappában minden *.csv)")
    ap.add_argument("--specs", help="specs.json (swaphoz); alapból a mappában keresi")
    ap.add_argument("--scalp", action="store_true", help="skalpoló próba (perces adathoz)")
    ap.add_argument("--portfolio", action="store_true",
                    help="csak long portfólió trendszűrővel (mozgóátlag fölött tart), napi adathoz")
    ap.add_argument("--symbols", help="vesszővel elválasztott szimbólumlista szűréshez")
    ap.add_argument("--split", type=float, default=0.6, help="a tanuló szakasz aránya (alap: 0.6)")
    ap.add_argument("--target-vol", type=float, default=0.10, help="cél éves volatilitás szimbólumonként")
    ap.add_argument("--commission-bps", type=float, default=0.0, help="jutalék oldalanként, bázispontban")
    args = ap.parse_args(argv)

    files: list[Path] = []
    for x in map(Path, args.inputs):
        files += sorted(x.glob("*.csv")) if x.is_dir() else [x]
    series = [load_series(f) for f in files]
    if args.symbols:
        keep = {x.strip().upper() for x in args.symbols.split(",")}
        series = [s for s in series if s.symbol.upper() in keep]
    specs_path = Path(args.specs) if args.specs else next(
        (p / "specs.json" for p in map(Path, args.inputs) if p.is_dir() and (p / "specs.json").exists()), None)
    specs = json.loads(specs_path.read_text()) if specs_path else {}
    print(f"Adat: {len(series)} szimbólum, " + ", ".join(
        f"{s.symbol} {len(s.c)} gyertya / {s.years:.1f} év" for s in series))
    print(f"Költségek: valódi MT5 spread{' + swap' if specs else ' (swap nélkül: nincs specs.json)'}"
          f"{f' + jutalék {args.commission_bps} bp' if args.commission_bps else ''}")
    kw = dict(target_vol=args.target_vol, commission_bps=args.commission_bps)

    if args.portfolio:
        fn, params = PORTFOLIO
        for label, extra in (("trendszűrő, 1x névérték", dict(vol_sizing=False)),
                             ("trendszűrő, volatilitáshoz méretezve", dict(target_vol=args.target_vol, max_lev=1.0))):
            print(report(evaluate(series, f"{label}", fn, params, specs, args.split,
                                  commission_bps=args.commission_bps, **extra), series, args.split))
        bh = combine([simulate(s, np.ones(len(s.c)), vol_sizing=False, a=cut(s, split_time(series, args.split))) for s in series
                      if cut(s, split_time(series, args.split)) < len(s.c) - 2])
        print(f"\n=== sima tartás, egyenlő súlyú portfólió (ellenőrző szakasz) ===\n  {fmt(bh)}")
        print(buy_hold(series, args.split))
    elif args.scalp:
        print(scalp_diagnostic(series))
        fn, params = SCALP
        print(report(evaluate(series, "skalpolás", fn, params, specs, args.split, vol_sizing=False,
                              commission_bps=args.commission_bps), series, args.split))
    else:
        for name, (fn, params) in STRATEGIES.items():
            print(report(evaluate(series, name, fn, params, specs, args.split, **kw), series, args.split))
        print(buy_hold(series, args.split))
    print("\nEgy múltbeli eredmény nem garantálja a jövőbelit. Csak az ELLENŐRZŐ sor számít.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
