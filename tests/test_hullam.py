import numpy as np
import pytest

from trader import hullam
from trader.hullam import SCALES, exit_trade, pivots, run, signals, study, swing_size, to_bars


def world(n=120_000, seed=0, spread=0.0, sd=2e-5):
    """Véletlen bolyongás 5 másodperces gyertyákban, gyertyánként 10 tickből."""
    r = np.random.default_rng(seed)
    mid = np.exp(np.cumsum(r.normal(0, sd / np.sqrt(10), n * 10)))
    ms = np.arange(n * 10) * 500 + 1_700_000_000_000
    return to_bars(ms, mid * (1 - spread / 2), mid * (1 + spread / 2))


def test_bars_keep_bid_and_ask():
    b = to_bars(np.array([0, 1000, 4999, 5000]), np.array([1, 3, 2, 5.0]), np.array([2, 4, 3, 6.0]))
    assert b["t"].tolist() == [0, 5] and b["bo"][0] == 1 and b["bh"][0] == 3 and b["bc"][0] == 2 and b["ah"][0] == 4


def test_pivots_alternate_and_do_not_see_the_future():
    d = world(20_000)
    mid = (d["bc"] + d["ac"]) / 2
    th = 2 * swing_size(d["t"], mid)
    full = pivots(d["t"], mid, th)
    assert len(full) > 100
    assert all(a[2] == -b[2] and a[1] * a[2] > b[1] * a[2] for a, b in zip(full, full[1:]))
    cut = 12_000
    part = pivots(d["t"][:cut], mid[:cut], (2 * swing_size(d["t"][:cut], mid[:cut])))
    assert part == [q for q in full if q[3] < cut]


def test_random_walk_has_no_edge_and_spread_is_paid():
    g, nt = [], []
    for seed in range(4):
        tr, fo = study("EURUSD", world(seed=seed, spread=1e-4))
        g += [x[4] / x[6] for x in tr]
        nt += [x[4] - x[5] for x in tr]
    assert len(g) > 5000
    assert abs(np.mean(g)) < 0.04
    assert np.mean(nt) == pytest.approx(1.0, abs=0.1)          # 1 bp spread oda-vissza
    assert abs(np.mean([f[3] for f in fo]) - 0.5) < 0.03


def test_every_pattern_occurs():
    names = {x[0] for x in study("EURUSD", world(200_000, 3))[0]}
    assert len(names) == 8


def test_stop_wins_when_both_are_hit():
    n = 10
    d = {k: np.full(n, 100.0) for k in hullam.COLS}
    d["t"] = np.arange(n) * 5
    d["bh"][3], d["bl"][3] = 105, 95
    g, net, risk = exit_trade(d, 1, 1, 98.0, 1.0, 1800)
    assert net == -2 and risk == 2
    d["bl"][3] = 100
    assert exit_trade(d, 1, 1, 98.0, 1.0, 1800)[1] == 2


def test_signal_examples():
    down5 = {x[0] for x in signals([11, 12, 10, 11, 7, 9, 6], 0.5)}       # 5-3 hullám, átfedés nélkül
    assert "öt hullám vége, fordulóra" in down5
    up = {x[0] for x in signals([0, 1, 0.5, 2, 1.2, 3, 2.2], 0.5)}
    assert "három emelkedő hullám, beszállás a visszahúzódásban" in up


def test_run_writes_report_and_noise_has_no_winner(tmp_path):
    for i, sym in enumerate(("EURUSD", "XAUUSD")):
        d = world(150_000, 10 + i, spread=2e-5)
        np.savez(tmp_path / f"{sym}.20260101.npz", **d)
    res = run(tmp_path)
    assert res["mintak"] and not any(r["nyertes"] for r in res["mintak"])
    assert (tmp_path / "hullam.txt").exists() and len(SCALES) == 2
