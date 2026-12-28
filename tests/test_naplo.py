import numpy as np
import pytest

from trader import naplo as n

T0 = n.unix("2026-12-29T00:00:00")           # kedd


def series(step, days=3):
    t = T0 + 300 * np.arange(days * 288)
    c = 100 * np.exp(step * np.arange(1, len(t) + 1))
    o = np.r_[100.0, c[:-1]]
    return np.column_stack([t, o, np.maximum(o, c), np.minimum(o, c), c])


def signals(p=70):
    return {m: {"ar": 50, "hir": p, "ok": ""} for m in n.MARKETS}


def test_belepes_mindig_a_leiras_utan():
    for s in range(0, 7200, 97):
        e, x = n.window(T0 + s)
        assert 600 <= e - (T0 + s) < 4200 and e % 3600 == 0 and x - e == 86400
    e, x = n.window(n.unix("2027-01-01T11:37:00"))
    assert n.iso(e) == "2027-01-01T12:00:00" and n.iso(x) == "2027-01-01T20:00:00"
    with pytest.raises(SystemExit):
        n.window(n.unix("2027-01-02T11:00:00"))


def test_egy_napra_egyszer_es_ertekeles(tmp_path):
    f = tmp_path / "n.csv"
    n.write(signals(), {m: -1 for m in n.MARKETS}, T0 + 3600, f)
    with pytest.raises(SystemExit):
        n.write(signals(20), {m: 1 for m in n.MARKETS}, T0 + 7200, f)
    x = series(1e-5)
    txt = n.evaluate(n.read_log(f), lambda m, a, b: x)
    assert "hír + ár | 8 | 100%" in txt and "csak ár | 0" in txt and "20 napos trend | 8 | 0%" in txt
    assert "Lezárt napok: 0, még nyitott jelzés: 8" in n.evaluate(n.read_log(f), lambda m, a, b: x[:300])


def test_napi_szabaly():
    up = series(1e-5, 1)
    assert n.day_rule(up, 1, 100, 0) == n.WIN and n.day_rule(up, -1, 100, 0) == -n.LOSS
    assert 0 < n.day_rule(up, 1, 1, 0) < n.WIN
    wild = up.copy(); wild[0, 2], wild[0, 3] = 110, 90
    assert n.day_rule(wild, 1, 10, 0) == -n.LOSS


def test_napi_szabaly_papiron_a_nap_elso_jelzeset_veszi():
    rng = np.random.default_rng(3)
    x = series(0, 90)
    c = 100 * np.exp(np.cumsum(rng.standard_t(3, len(x)) * 3e-4))
    x = np.column_stack([x[:, 0], np.r_[100, c[:-1]], np.maximum(c, np.r_[100, c[:-1]]), np.minimum(c, np.r_[100, c[:-1]]), c])
    one, both = n.stop_rule({"XAU": x}, T0 + 40 * n.DAY, 20), n.stop_rule({"XAU": x, "XAG": x}, T0 + 40 * n.DAY, 20)
    assert one.split()[0] == both.split()[0] and "1:10 |" in one
    assert n.stop_rule({"XAU": x}, T0 + 100 * n.DAY, 5) == "még nem volt erős jelzés"
