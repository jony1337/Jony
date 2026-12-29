import numpy as np

from test_piacteszt import mk
from trader import atlag50 as a
from trader.piacteszt import Bars


def test_veletlen_aron_nincs_idozites_es_trendben_van():
    js = a.run([mk(3000, seed=i) for i in range(10)])[1]
    assert abs(js["minden piac | 50 nap"]["idozites_t"]) < 3
    b = mk(3000, seed=1)
    wave = np.exp(0.5 * np.sin(np.arange(3000) / 60))
    w = Bars(b.sym, b.cls, b.t, b.o * wave, b.h * wave, b.l * wave, b.c * wave, b.half, b.swap)
    assert a.run([w])[1]["minden piac | 50 nap"]["idozites_t"] > 3


def test_nem_lat_elore():
    b = mk(800)
    cut = Bars(b.sym, b.cls, *(x[:600] for x in (b.t, b.o, b.h, b.l, b.c, b.half)), b.swap)
    np.testing.assert_allclose(a.rule(b, 50)[1][:500], a.rule(cut, 50)[1][:500])
