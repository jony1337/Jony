import numpy as np

from trader import konyvek, kriptonap
from trader.piacteszt import DAY, Bars


def test_konyvek_tablazat():
    rng = np.random.default_rng(1)
    bars = []
    for s, cls in (("XAUUSD", "nemesfem"), ("EURUSD", "deviza-fo")):
        c = np.exp(np.cumsum(rng.normal(0, 0.01, 900)))
        bars.append(Bars(s, cls, np.arange(900) * DAY, c, c * 1.001, c * 0.999, c, np.full(900, 1e-4), (0.0, 0.0)))
    days, cols = konyvek.table(bars)
    assert len(days) == 900 and "arany|sima tartás (long)" in cols and "szeles|trendkövetés 1/3/12 hó (long+short)" in cols
    assert all(len(v) == 900 for v in cols.values())


def test_a_kripto_modszerek_nem_latnak_a_jovobe():
    rng = np.random.default_rng(2)
    n, m = 700, 24
    days = np.arange(18500, 18500 + n)
    syms = ["BTCUSDT", "ETHUSDT"] + [f"X{i}USDT" for i in range(m - 2)]
    c = np.exp(np.cumsum(rng.normal(0, 0.03, (n, m)), 0))
    q, f = rng.uniform(1e6, 1e8, (n, m)), rng.normal(1e-4, 3e-4, (n, m))
    a = kriptonap.strategies(days, syms, c, q, f)
    k = 600
    b = kriptonap.strategies(days[:k], syms, c[:k], q[:k], f[:k])
    for name in a:
        np.testing.assert_allclose(a[name][:k], b[name], atol=1e-12, err_msg=name)
        assert name == "díjbeszedés fedezve (BTC, ETH)" or abs(a[name].mean() / a[name].std() * np.sqrt(n)) < 4
