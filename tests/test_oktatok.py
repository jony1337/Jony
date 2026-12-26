import numpy as np
import pytest

from trader.oktatok import RULES, Market, ny_time, run
from trader.hullam import to_bars

T0 = 1_760_313_600                 # 2025-10-13 hétfő, 00:00 UTC


def world(days=40, seed=0, spread=1e-5, sd=4e-5):
    r = np.random.default_rng(seed)
    n = days * 17280
    mid = 100 * np.exp(np.cumsum(r.normal(0, sd / 2, n * 4)))
    ms = (T0 * 1000) + np.arange(n * 4) * 1250
    return to_bars(ms, mid * (1 - spread / 2), mid * (1 + spread / 2))


def trades(d):
    m = Market(d, True)
    for f in RULES:
        f(m)
    return m.out


def test_new_york_clock():
    t = np.array([1_767_798_000, 1_783_522_800])        # 2026-01-07 15:00 UTC (tél), 2026-07-08 15:00 UTC (nyár)
    assert (ny_time(t, True) % 86400 // 3600).tolist() == [10, 11]
    assert (ny_time(t, False) % 86400 // 3600).tolist() == [8, 8]


def test_rules_trade_and_random_walk_has_no_edge():
    out = [x for seed in range(3) for x in trades(world(seed=seed))]
    names = {x[0] for x in out}
    assert len(names) >= 9
    r = np.array([x[2] / x[4] for x in out])
    assert abs(np.clip(r, -3, 3).mean()) < 4 * np.clip(r, -3, 3).std() / np.sqrt(len(r))
    assert np.mean([x[2] - x[3] for x in out]) == pytest.approx(0.1, abs=0.02)


def test_rules_do_not_see_the_future():
    d = world(30, 5)
    cut = 20 * 17280
    head = {k: v[:cut] for k, v in d.items()}
    last = (ny_time(d["t"][:cut], True)[-1] // 86400) - 2          # ami a vágás előtt lezárult
    pick = lambda out: sorted(x for x in out if x[1] <= last)
    assert pick(trades(head)) == pick(trades(d))


def test_run(tmp_path):
    np.savez(tmp_path / "XAUUSDT.202510.npz", **world(30, 7))
    (tmp_path / "utc").touch()
    assert run(tmp_path)["sorok"] and (tmp_path / "oktatok.txt").exists()


def test_quotes_from_trades():
    pytest.importorskip("pandas")
    from trader.nyilvanos import quotes
    ms, bid, ask = quotes(np.arange(4), np.array([100.0, 101, 99, 98.5]), np.array([True, False, True, False]))
    assert ms.tolist() == [1, 2, 3] and bid.tolist() == [100, 99, 98.5] and ask.tolist() == [101, 101, 98.5]
