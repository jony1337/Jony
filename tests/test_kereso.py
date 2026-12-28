import numpy as np

from trader import kereso as k
from trader.piacteszt import DAY, Bars


def walk(seed, days=700, step=3600, sym="EURUSD", drift=None):
    rng = np.random.default_rng(seed)
    d = np.arange(days)
    d = d[(d + 3) % 7 < 5]                              # 1970-01-01 csütörtök; a hétvége kimarad
    t = (d[:, None] * DAY + np.arange(0, DAY, step)[None, :]).ravel()
    r = rng.normal(0, 0.001, len(t))
    if drift is not None:
        r = drift(t, r)
    c = np.exp(np.cumsum(r))
    o = np.r_[1.0, c[:-1]]
    w = np.abs(rng.normal(0, 0.0004, len(t)))
    return Bars(sym, "deviza-fo", t, o, np.maximum(o, c) * (1 + w), np.minimum(o, c) * (1 - w), c,
                np.full(len(t), 0.00005), (0.0, 0.0))


def test_a_jelzesek_nem_latnak_a_jovobe():
    b, p = walk(1, 300), walk(2, 300)
    cut = 3000
    full = k.signals(b, 3600, [(p.c, 1)])
    short = Bars(b.sym, b.cls, *(x[:cut] for x in (b.t, b.o, b.h, b.l, b.c, b.half)), b.swap)
    part = k.signals(short, 3600, [(p.c[:cut], 1)])
    assert full.keys() == part.keys()
    for name in full:
        np.testing.assert_array_equal(full[name][:cut], part[name], err_msg=name)
    f1, f2 = k.filters(b, 3600), k.filters(short, 3600)
    for key in f1:
        np.testing.assert_array_equal(f1[key][:cut], f2[key])


def test_kimenetel_stop_cel_es_koltseg():
    b = walk(3, 200)
    for su, tu in k.EXITS.values():
        for d, (net, ex) in k.outcomes(b, 3600, 24, su, tu).items():
            u = k._sigma(b.c, 120) * np.sqrt(24)
            for i in (200, 777, 1500, 2222):
                e, entry = i + 1, b.o[i + 1]
                stop, target = entry * (1 - d * su * u[i]), entry * (1 + d * tu * u[i])
                px, cost, x = b.c[e + 23], 0.0001, e + 23
                for j in range(e, e + 24):
                    if (b.l[j] <= stop) if d > 0 else (b.h[j] >= stop):
                        px, cost, x = (min if d > 0 else max)(stop, b.o[j]), 0.00015, j
                        break
                    if np.isfinite(target) and ((b.h[j] >= target) if d > 0 else (b.l[j] <= target)):
                        px, x = target, j
                        break
                assert ex[i] == x
                assert abs(net[i] - (d * (px / entry - 1) - cost)) < 1e-12


def test_egyszerre_egy_pozicio():
    s = np.array([1, 1, 0, -1, 1, 0], np.int8)
    ex = {1: np.array([3, 4, 9, 9, 5, 9]), -1: np.array([9, 9, 9, 5, 9, 9])}
    assert k.take(s, ex).tolist() == [0, 3]


def test_veletlen_arbol_nem_lesz_bizonyitott_szabaly():
    bars = [walk(10 + i, sym=s) for i, s in enumerate(("EURUSD", "GBPUSD"))]
    r = k.search(bars, 3600, log=lambda *a, **q: None)
    assert r["probalt"] > 1000
    assert not [c for c in r["jeloltek"] if c["zarovizsga"][1] >= r["kell_t"]]


def test_az_elrejtett_szabalyt_megtalalja():
    def drift(t, r):
        return r + np.where((t % DAY // 3600 >= 10) & (t % DAY // 3600 < 14), 0.0004, 0.0)
    bars = [walk(20 + i, sym=s, drift=drift) for i, s in enumerate(("EURUSD", "GBPUSD"))]
    r = k.search(bars, 3600, log=lambda *a, **q: None)
    won = [c["szabaly"][0] for c in r["jeloltek"] if c["zarovizsga"][1] >= r["kell_t"]]
    assert "mindig vesz szerveridő 10 órakor" in won
