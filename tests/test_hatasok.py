import numpy as np

from trader import hatasok as h
from trader.piacteszt import DAY, Bars


def hourly(days=400, seed=0, sym="US500", bump=None):
    rng = np.random.default_rng(seed)
    d = np.arange(15000, 15000 + days)
    d = d[(d + 3) % 7 < 5]
    t = (d[:, None] * DAY + np.arange(24)[None] * 3600).ravel()
    r = rng.normal(0, 0.001, len(t)) + (0 if bump is None else bump(t % DAY // 3600))
    c = np.exp(np.cumsum(r))
    o = np.r_[1.0, c[:-1]]
    return Bars(sym, "index", t, o, np.maximum(o, c), np.minimum(o, c), c, np.full(len(t), 1e-4), (0.0, 0.0))


def test_ablak_ejszaka_es_nappal():
    b = hourly(bump=lambda hour: np.where((hour >= 17) & (hour < 22), 0.001, 0.0))
    day, night = h.window(b, 17, 22), h.window(b, 23, 16, 1)
    assert abs(day[2].mean() - 0.005) < 5e-4 and abs(night[2].mean()) < 5e-4
    np.testing.assert_allclose(day[2] - day[1], 2e-4, atol=1e-9)
    i = np.flatnonzero((b.t // DAY == night[0][3]) & (b.t % DAY == 16 * 3600))[0]
    assert abs(night[2][3] - (b.o[i] / b.o[i - 17] - 1)) < 1e-12        # 23 órától másnap 16 óráig 17 gyertya


def test_csak_a_megadott_napok():
    b = hourly()
    d = int(b.t[24 * 50] // DAY)
    assert h.window(b, 20, 20, 1, {d})[0].tolist() == [d]


def test_fed_napok():
    assert len(h.FOMC) == len(set(h.FOMC)) == 7 + 16 * 8
    assert all(np.datetime64(x).astype("datetime64[D]").astype(int) % 7 in (5, 6, 0) for x in h.FOMC)   # kedd-csütörtök


def test_keresztmetszet_nem_lat_elore():
    rng = np.random.default_rng(1)
    bars = []
    for k in range(12):
        c = np.exp(np.cumsum(rng.normal(0, 0.01, 1500)))
        o = np.r_[1.0, c[:-1]]
        bars.append(Bars(f"X{k}", "reszveny", np.arange(1500) * DAY, o, np.maximum(o, c), np.minimum(o, c), c,
                         np.full(1500, 1e-4), (0.0, 0.0)))
    _, _, g = h.cross(bars, lambda lp: -h.back(5)(lp))
    assert abs(g.mean() / g.std() * np.sqrt(len(g))) < 3.5
    cut = [Bars(b.sym, b.cls, *(x[:1000] for x in (b.t, b.o, b.h, b.l, b.c, b.half)), b.swap) for b in bars]
    np.testing.assert_allclose(h.cross(cut, lambda lp: -h.back(5)(lp))[2][:998], g[:998], atol=1e-12)
