import json

import numpy as np
import pytest

from trader.piacteszt import (DAILY, HOURLY, Bars, bad_bars, classify, e_window, import_csv, load, pnl, run, shapes, stats, swap_fraction, usable_hours,
                              trades)


def mk(n=3000, step=86400, seed=0, sym="X", cls="index", sd=0.01, half=0.0, swap=(0.0, 0.0), drift=0.0):
    rng = np.random.default_rng(seed)
    t = 1_199_145_600 + step * np.arange(int(n * 1.5), dtype=np.int64)
    t = t[(t // 86400 + 3) % 7 < 5][:n]
    c = 100 * np.exp(np.cumsum(rng.normal(drift, sd, n)))
    o = np.r_[100.0, c[:-1]]
    h, l = np.maximum(o, c) * (1 + sd / 4), np.minimum(o, c) * (1 - sd / 4)
    return Bars(sym, cls, t, o, h, l, c, np.full(n, half), swap)


@pytest.mark.parametrize("name", DAILY)
def test_daily_signals_do_not_see_the_future(name):
    b = mk(1500)
    k = 1100
    cutb = Bars(b.sym, b.cls, *(x[:k] for x in (b.t, b.o, b.h, b.l, b.c, b.half)), b.swap)
    full, part = DAILY[name](b), DAILY[name](cutb)
    # a hónapforduló a naptárat használja, ezért a levágott sor legvégét kihagyjuk
    np.testing.assert_allclose(full[:k - 3], part[:k - 3])


def test_shapes_do_not_see_the_future():
    b = mk(1500)
    cutb = Bars(b.sym, b.cls, *(x[:1100] for x in (b.t, b.o, b.h, b.l, b.c, b.half)), b.swap)
    for name, (cond, _) in shapes(cutb).items():
        assert (shapes(b)[name][0][:1100] == cond).all(), name


def test_pnl_costs_and_swap():
    b = mk(500, half=0.0005, swap=(-0.0001, 0.00005))
    free = mk(500)
    w = np.ones(500)
    d = pnl(free, w) - pnl(b, w)
    nights = (b.t[-1] - b.t[1]) / 86400
    assert d.sum() == pytest.approx(0.0005 + 0.0001 * nights)
    assert (pnl(b, -w) - pnl(free, -w)).sum() == pytest.approx(-0.0005 + 0.00005 * nights)


@pytest.mark.parametrize("name", list(HOURLY)[:3])
def test_hourly_entries_do_not_see_the_future(name):
    """Bármely pillanatban ugyanazok a belépők látszanak, mint utólag: se több, se kevesebb."""
    b = mk(1200, 3600, 3, sd=0.002)
    full = HOURLY[name](b)
    for k in range(200, 1200, 7):
        cutb = Bars(b.sym, b.cls, *(x[:k] for x in (b.t, b.o, b.h, b.l, b.c, b.half)), b.swap)
        lim = k - 1 if name != "ázsiai sáv kitörése" else k - 24  # ott a kilépés órája a nap végén derül ki
        assert [e for e in HOURLY[name](cutb) if e[0] < lim] == [e for e in full if e[0] < lim]


def test_random_walk_has_no_edge_hourly():
    for name, fn in HOURLY.items():
        g = [x[1] for b in (mk(12000, 3600, s, sd=0.002) for s in range(4)) for x in trades(b, fn(b))]
        assert abs(np.mean(g)) < 4 * np.std(g) / np.sqrt(len(g)), name


def test_window_charges_swap_only_overnight():
    b = mk(3000, 3600, swap=(-0.001, 0))
    over, intra = trades(b, e_window(b, 23, 9)), trades(b, e_window(b, 1, 9))
    assert all(n < g - 9 for _, g, n in over)
    assert all(n == pytest.approx(g) for _, g, n in intra)


def test_classify_and_swap():
    assert classify("XAUUSD", "Metals\\XAUUSD", 0) == "nemesfem"
    assert classify("EURUSD", "Forex\\Majors\\EURUSD", 0) == "deviza-fo"
    assert classify("USDTRY", "Forex\\Exotic\\USDTRY", 0) == "deviza-egzotikus"
    assert classify("US500", "Indexes\\US500", 3) == "index"
    assert classify("ZZZZ", "Nasdaq\\ZZZZ", 32) is None
    assert swap_fraction({"swap_mode": 1, "point": 0.01, "swap_long": -50, "swap_short": 20}, 1000) == pytest.approx((-5e-4, 2e-4))
    assert swap_fraction({"swap_mode": 5, "swap_long": -3.6, "swap_short": 0}, 1)[0] == pytest.approx(-1e-4)


def test_split_and_end_to_end(tmp_path):
    specs = {}
    for i, (sym, cls) in enumerate([("AAPL", "reszveny"), ("US500", "index"), ("XAUUSD", "nemesfem")]):
        for tf, step, n in (("D1", 86400, 2500), ("H1", 3600, 9000)):
            b = mk(n, step, i, sym, cls, 0.01 if tf == "D1" else 0.002)
            px = {"o": b.o.copy(), "h": b.h.copy(), "l": b.l.copy(), "c": b.c.copy()}
            if sym == "AAPL" and tf == "D1":
                for x in px.values():
                    x[1000:] /= 4
            np.savez(tmp_path / f"{sym}.{tf}.npz", t=b.t, spread=np.zeros(n), **px)
        specs[sym] = {"cls": cls, "swap_mode": 0}
    (tmp_path / "specs.json").write_text(json.dumps(specs))
    bars, bad = load(tmp_path, "D1")
    aapl = next(b for b in bars if b.sym == "AAPL")
    assert not bad and len(aapl.c) == 2500 and np.abs(np.diff(np.log(aapl.c))).max() < 0.1
    res = run(tmp_path)
    assert res["D1"]["index"]["trendkövetés 1/3/12 hó (long+short)"]["evek"] > 5
    assert (tmp_path / "eredmeny.txt").exists()


def test_stats_scaling():
    r = np.random.default_rng(1).normal(0.0005, 0.01, 2520)
    s = stats(np.arange(2520) * 365 // 252, r)
    assert s["sharpe"] == pytest.approx(r.mean() / r.std() * np.sqrt(252), abs=0.02)


def test_import_csv(tmp_path):
    for tf, step, n in (("D1", 86400, 2000), ("H1", 3600, 9000)):
        d = tmp_path / "regi" / tf
        d.mkdir(parents=True)
        for sym in ("EURUSD", "US500", "XAUUSD"):
            b = mk(n, step, sd=0.002)
            rows = [f"{np.datetime64(int(t), 's')}+00:00,{o},{h},{l},{c},0,0.0"
                    for t, o, h, l, c in zip(b.t, b.o, b.h, b.l, b.c)]
            (d / f"{sym}.csv").write_text("time,open,high,low,close,volume,spread\n" + "\n".join(rows))
        (d / "specs.json").write_text(json.dumps({"US500": {"swap_mode": 5, "swap_long": -6, "swap_short": 1}}))
    import_csv(tmp_path / "regi", tmp_path / "uj")
    bars, bad = load(tmp_path / "uj", "D1")
    assert not bad and {b.sym: b.cls for b in bars} == {"EURUSD": "deviza-fo", "US500": "index", "XAUUSD": "nemesfem"}
    assert next(b for b in bars if b.sym == "US500").swap[0] == pytest.approx(-6 / 36000)
    run(tmp_path / "uj")


def test_swap_modes_and_longest_segment(tmp_path):
    ix = {"cls": "index", "contract": 1, "swap_long": -1.0, "swap_short": 0.5}
    for mode in (2, 3, 4):
        assert swap_fraction({**ix, "swap_mode": mode}, 5000)[0] == pytest.approx(-1 / 5000)
    fx = {"cls": "deviza-fo", "contract": 100_000, "swap_mode": 2, "swap_long": -5.0, "swap_short": 1}
    assert swap_fraction(fx, 1.1)[0] == pytest.approx(-5e-5)
    b = mk(2500)
    t = b.t.copy()
    t[2000:] += 60 * 86400                      # kéthónapos lyuk a végén
    np.savez(tmp_path / "US500.D1.npz", t=t, o=b.o, h=b.h, l=b.l, c=b.c, spread=np.zeros(2500))
    (tmp_path / "specs.json").write_text(json.dumps({"US500": {"cls": "index", "swap_mode": 0}}))
    bars, bad = load(tmp_path, "D1")
    assert not bad and len(bars[0].c) == 2000


def test_rollover_spread_is_wider(tmp_path):
    b = mk(9000, 3600)
    np.savez(tmp_path / "EURUSD.H1.npz", t=b.t, o=b.o, h=b.h, l=b.l, c=b.c, spread=np.zeros(9000))
    (tmp_path / "specs.json").write_text(json.dumps({"EURUSD": {"cls": "deviza-fo", "swap_mode": 0}}))
    x = load(tmp_path, "H1")[0][0]
    hr = x.t % 86400 // 3600
    assert x.half[hr == 1][0] == pytest.approx(5 * x.half[hr == 12][0])


def test_download_adds_closed_indices_and_resumes(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace as NS

    from trader import piacteszt

    b = mk(600)
    rates = {"time": b.t, "open": b.o, "high": b.h, "low": b.l, "close": b.c, "spread": np.ones(600)}
    asked = []

    class Rates(dict):
        def __len__(self):
            return 600

    def sym(name, path, mode):
        return NS(name=name, path=path, trade_calc_mode=-1, trade_mode=mode, visible=True, point=0.01,
                  trade_contract_size=1, swap_mode=0, swap_long=0, swap_short=0, currency_profit="USD",
                  currency_base="USD", volume_min=0.1)
    syms = [sym("US500", "Indexes\\US500", 0), sym("XCUUSD", "Metals\\XCUUSD", 3), sym("AAPL", "Nasdaq\\AAPL", 0)]
    fake = NS(initialize=lambda: True, shutdown=lambda: None, last_error=lambda: 0, symbols_get=lambda: syms,
              symbol_info=lambda n: next(s for s in syms if s.name == n), TIMEFRAME_D1=1, TIMEFRAME_H1=2,
              copy_rates_from_pos=lambda n, *a: asked.append(n) or Rates(rates))
    monkeypatch.setitem(sys.modules, "MetaTrader5", fake)
    monkeypatch.setattr(piacteszt.time, "sleep", lambda s: None)
    piacteszt.download(tmp_path)
    specs = json.loads((tmp_path / "specs.json").read_text())
    assert {k: v["cls"] for k, v in specs.items()} == {"US500": "index", "XCUUSD": "nyersanyag"}
    asked.clear()
    piacteszt.download(tmp_path)
    assert not asked


def test_daily_open_spread_bad_bar_and_swap(tmp_path):
    b = mk(2500)
    t = b.t + (np.arange(2500) // 5) * 2 * 86400          # ötnapos hetek
    o, c = b.o.copy(), b.c.copy()
    o[1200] *= 9                                          # hibás nyitó
    c[1800] *= 3                                          # hibás záró
    np.savez(tmp_path / "GBPZAR.D1.npz", t=t, o=o, h=np.maximum(o, c), l=np.minimum(o, c), c=c, spread=np.zeros(2500))
    (tmp_path / "specs.json").write_text(json.dumps({"GBPZAR": {
        "cls": "deviza-egzotikus", "swap_mode": 5, "swap_long": 33, "swap_short": -200}}))
    x = load(tmp_path, "D1")[0][0]
    assert len(x.c) == 2498 and np.abs(np.log(x.o[1:] / x.c[:-1])).max() < 0.2
    gap = np.diff(x.t, prepend=x.t[0]) > 1.5 * 86400
    assert x.half[gap] * 2e4 == pytest.approx(60) and x.half[~gap] * 2e4 == pytest.approx(25)
    assert x.swap == (0.0, pytest.approx(-0.2 / 365))


def test_real_crash_is_kept():
    c = np.r_[np.full(50, 1.0), np.full(50, 0.7)]
    assert not bad_bars(np.r_[1.0, c[:-1]], c, 0.2).any()


def test_hibas_oras_szakaszok_kimaradnak():
    day = int(np.datetime64("2014-06-02", "s").astype(np.int64))
    full = day + np.arange(24) * 3600
    t = np.r_[full, day + 86400, full + 400 * 86400]          # teljes nap, napi egy gyertya, majd egy 2015-ös nap
    assert usable_hours("US500", t).tolist() == [True] * 24 + [False] + [True] * 24
    assert usable_hours("CADJPY", t).sum() == 24
    assert not usable_hours("FRA40", t).any()
