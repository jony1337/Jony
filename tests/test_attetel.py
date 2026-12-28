import numpy as np

from trader import attetel as a
from trader.piacteszt import DAY, Bars


def bars(c, half=0.0, swap=0.0):
    c = np.asarray(c, float)
    o = np.r_[c[0], c[:-1]]
    return Bars("XAUUSD", "nemesfem", np.arange(len(c)) * 3600, o, np.maximum(o, c), np.minimum(o, c), c,
                np.full(len(c), half), (swap, 0.0))


def sim(b, lever, lot=1e-9):
    return a.simulate(b, np.ones(len(b.c)), lever, lot, np.array([DAY]), span=5 * DAY)


def test_attetel_nelkul_az_arat_koveti():
    c = np.linspace(100, 110, 24 * 7)
    r = sim(bars(c), 1)
    assert abs(r["veg"][0] / a.START - c[24 * 6 - 1] / c[23]) < 2e-3


def test_szazszoros_attetelnel_felszazalekos_eses_kenyszerzar():
    c = np.full(24 * 7, 100.0)
    c[30:] = 99.4
    r = sim(bars(c), 100)
    assert r["kenyszer"][0] >= 1 and 0.4 * a.START < r["veg"][0] < 0.51 * a.START
    assert sim(bars(c), 10)["kenyszer"][0] == 0


def test_kicsi_szamla_nem_tud_kotni():
    b = bars(np.full(24 * 7, 4000.0))
    assert not sim(b, 5, lot=1.0)["kotott"][0]       # 584*5 < 4000
    assert sim(b, 10, lot=1.0)["kotott"][0]


def test_koltseg_es_swap_fogyaszt():
    r = sim(bars(np.full(24 * 7, 100.0), half=0.001, swap=-0.0001), 10)
    assert r["veg"][0] < a.START * 0.99


def test_elony_nelkul_a_nagy_attetel_nullaz():
    rows = {r["attetel"]: r for r in a.coin_flip(1.0, 15.0, 0.0, 500, n=2000)}
    assert rows[100]["nullazva%"] > 90 and rows[1]["nullazva%"] == 0
