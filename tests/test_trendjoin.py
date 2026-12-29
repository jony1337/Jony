import numpy as np

from test_kitores import z
from trader import kitores as k
from trader import trendjoin as tj


def gappy(seed, trend=0.0):
    """Minden harmadik nap 5%-os nyitórés nagy forgalommal; `trend`: réses napon tovább emelkedik."""
    g = k.grid(z(seed, 400, m=60))
    f = np.ones(len(g["day"]))
    f[2::3] = 1.05
    lvl = np.cumprod(f)
    for q in "ohlc":
        g[q] = g[q] * lvl[:, None]
        g[q][2::3] *= np.exp(trend * np.arange(78) / 78)
    g["v"][2::3] *= 5
    return g


def test_veletlen_aron_nulla_koruli_es_valodi_hatast_megtalal():
    a = np.array([t for i in range(12) for t in tj.trades(gappy(i)) if t[1] == t[1]])
    assert len(a) > 300 and abs(a[:, 1].mean() / a[:, 1].std() * len(a) ** 0.5) < 3
    c = np.array([t[2] for i in range(12) for t in tj.trades(gappy(i))])      # minden jelölt nap, belépés nélküliek is
    assert len(c) > len(a) and abs(c.mean() / c.std() * len(c) ** 0.5) < 3
    b = np.array([t for i in range(12) for t in tj.trades(gappy(i, 0.03)) if t[1] == t[1]])
    assert b[:, 1].mean() / b[:, 1].std() * len(b) ** 0.5 > 4


def test_kiszallas_harmadonkent():
    o = np.full(78, 100.0); h, l, c = o + 0.5, o - 0.5, o.copy()
    h[0] = 100.5
    h[10], c[10] = 101.2, 101.0                              # belépés 100,5-en; stop 0,99 * 100,5 = 99,495
    h[11:], l[11:], c[11:], o[11:] = 110, 101, 109, 101
    r = tj.one_day(o, h, l, c, np.zeros(78), 90)
    R = 100.5 - 99.495
    assert abs(r - (R + 2 * R + 8.5) / 3 / 100.5) < 1e-9


def test_nem_lat_elore():
    g = gappy(3)
    cut = {q: v[:200] for q, v in g.items()}
    a, b = tj.trades(g), tj.trades(cut)
    np.testing.assert_allclose(a[:len(b)], b)
