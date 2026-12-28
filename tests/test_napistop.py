import numpy as np

from trader import napistop as n


def bars(px, half=0.0):
    px = np.asarray(px, float)
    b, a = px * (1 - half), px * (1 + half)
    o = np.r_[px[0], px[:-1]]
    d = {"t": np.arange(len(px)) * 60}
    for s, x, f in (("b", b, 1 - half), ("a", a, 1 + half)):
        oo = o * f
        d |= {s + "o": oo, s + "c": x, s + "h": np.maximum(oo, x), s + "l": np.minimum(oo, x)}
    return d


def at(row, notional):
    return row[np.argmin(np.abs(n.GRID - notional))]


def test_cel_es_veszteseghatar():
    up, down = bars(np.linspace(100, 101, 200)), bars(np.linspace(100, 99, 200))
    assert at(n.day_result(up, 0, 200, 1, 0), 58_400) == n.WIN
    assert abs(at(n.day_result(up, 0, 200, -1, 0), 58_400) + n.LOSS) < 1e-6
    assert abs(at(n.day_result(down, 0, 200, 1, 0), 58_400) + n.LOSS) < 1e-6
    small = n.day_result(up, 0, 200, 1, 0)
    assert abs(small[0] - n.GRID[0] * 0.01) < 0.05            # kis kötésnél a nap végéig tart


def test_res_a_hatart_tulszalad():
    px = np.r_[np.full(50, 100.0), np.full(50, 98.0)]
    d = bars(px)
    d["bo"][50] = 98.0                                          # a nyitóár is már a rés alatt van
    assert at(n.day_result(d, 0, 100, 1, 0), 58_400) < -1000


def test_veletlen_arakon_a_varhato_ertek_a_koltseg():
    rng = np.random.default_rng(0)
    out = [at(n.day_result(bars(100 * np.exp(np.cumsum(rng.normal(0, 2e-4, 600)))), 0, 600, 1, 1e-4), 20_000) for _ in range(3000)]
    assert -4 < np.mean(out) < 0


def test_elony_nelkul_a_szamla_fogy():
    tab = np.tile(np.where(np.random.default_rng(1).random(500) < 0.40, 25.0, -30.0)[:, None], (1, len(n.GRID)))
    a = n.account(tab, 100, 252)
    assert a["12 hónap"][1] > 80 and a["1 hónap"][0] < n.START
