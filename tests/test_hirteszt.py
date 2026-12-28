import numpy as np

from trader import hirek, hirteszt as h
from trader.piacteszt import DAY, Bars


def world(effect, seed=0, days=2200):
    """Véletlen ár, amelyet az egy órával korábbi `konfliktus` hír `effect` erősen mozgat."""
    rng = np.random.default_rng(seed)
    n = days * 24
    t0 = int(np.datetime64("2016-01-04", "s").astype(np.int64))
    nt = t0 + np.arange(n) * 3600
    x = rng.normal(0, 1, (n, len(hirek.COLS)))
    x[:, [0, 3, 8]] = np.exp(8 + 0.1 * x[:, [0, 3, 8]])
    r = rng.normal(0, 0.001, n)
    r[4:] += effect * 0.001 * x[1:-3, 2]
    c = np.exp(np.cumsum(r))
    o = np.r_[1.0, c[:-1]]
    keep = (nt // DAY + 3) % 7 < 5
    b = Bars("X", "nemesfem", nt, o, np.maximum(o, c), np.minimum(o, c), c, np.full(n, 1e-5), (0.0, 0.0))
    return Bars(b.sym, b.cls, *(q[keep] for q in (b.t, b.o, b.h, b.l, b.c, b.half)), b.swap), nt, x


def test_valodi_hirhatast_megtalal_es_nem_talal_ki_semmit():
    b, nt, x = world(0.3)
    r = h.study(b, b.t, nt, h.news_features(x))
    assert r[4, "ár + hír"][0] > 0.05 and abs(r[4, "ár + elcsúsztatott hír"][0]) < 0.03
    b, nt, x = world(0.0, seed=1)
    r = h.study(b, b.t, nt, h.news_features(x))
    assert abs(r[4, "ár + hír"][0]) < 0.03


def test_a_hirmutatok_nem_latnak_elore():
    _, _, x = world(0.0, days=100)
    np.testing.assert_allclose(h.news_features(x)[:1500], h.news_features(x[:1500]), atol=1e-12)


def test_szerverido():
    s = np.array([np.datetime64("2026-07-01T17:00", "s"), np.datetime64("2026-12-01T17:00", "s")]).astype(np.int64)
    assert ((h.to_utc(s) % DAY) // 3600).tolist() == [14, 15]
