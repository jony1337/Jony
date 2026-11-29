import numpy as np
import pytest

from trader.research import Series, combine, evaluate, sig_breakout, sig_ema_trend, simulate, STRATEGIES


def rw(n=6000, seed=0, spread_bp=1.0, sym="X"):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.003, n)))
    o = np.r_[c[0], c[:-1]]
    t = 1_600_000_000 + 3600 * np.arange(n, dtype=float)
    return Series(sym, t, o, np.maximum(o, c) * 1.0005, np.minimum(o, c) * 0.9995, c, c * spread_bp / 1e4)


def test_no_edge_on_random_walk():
    # véletlen bolyongáson egyik trendstratégia sem lehet szisztematikusan nyerő költség előtt
    sh = [simulate(s, sig_ema_trend(s, 20, 100), vol_sizing=False).gross.mean()
          for s in (rw(seed=i, spread_bp=0) for i in range(20))]
    assert abs(np.mean(sh)) < 3 * np.std(sh) / np.sqrt(len(sh)) + 1e-12


def test_no_lookahead():
    # ha a jelzés a jövőt látná (a következő gyertya iránya), óriási hozam jönne; a miénk nem lát
    s = rw(spread_bp=0)
    cheat = np.sign(np.r_[s.o[2:] / s.o[1:-1] - 1, 0, 0])
    honest = sig_breakout(s, 20, 10)
    assert simulate(s, cheat, vol_sizing=False).sharpe > 20
    assert simulate(s, honest, vol_sizing=False).sharpe < 3


def test_flipping_every_bar_pays_spread():
    s = rw(n=1000, spread_bp=2.0)
    flip = np.where(np.arange(1000) % 2 == 0, 1.0, -1.0)
    r = simulate(s, flip, vol_sizing=False)
    # minden gyertyán 2 egység forgalom × fél spread (1 bp) ≈ 2 bp költség gyertyánként
    assert (r.gross - r.ret).mean() == pytest.approx(2e-4, rel=0.05)


def test_swap_applied_to_held_position():
    s = rw(n=500, spread_bp=0)
    r = simulate(s, np.ones(500), vol_sizing=False, swap=(-0.0001, 0.0))
    assert (r.ret - r.gross)[5:].mean() == pytest.approx(-0.0001 / 24, rel=0.01)


def test_evaluate_runs_and_combines_by_time():
    series = [rw(seed=1, sym="A"), rw(n=4000, seed=2, sym="B")]
    fn, params = STRATEGIES["breakout"]
    ev = evaluate(series, "breakout", fn, params, {}, 0.6)
    assert set(ev["per_symbol"]) == {"A", "B"} and ev["test"].trades > 0
    c = combine([simulate(s, np.ones(len(s.c)), vol_sizing=False) for s in series])
    assert len(c.ret) == 5999


def test_portfolio_mode_runs(tmp_path, capsys):
    import csv
    from trader.research import main
    for sym, seed in (("AAA", 1), ("BBB", 2)):
        s = rw(n=1500, seed=seed)
        with open(tmp_path / f"{sym}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["time", "open", "high", "low", "close", "volume", "spread"])
            for i in range(len(s.c)):
                w.writerow([__import__("datetime").datetime.fromtimestamp(s.t[i], __import__("datetime").timezone.utc).isoformat(), s.o[i], s.h[i], s.l[i], s.c[i], 0, s.spread[i]])
    assert main([str(tmp_path), "--portfolio"]) == 0
    assert "egyenlő súlyú portfólió" in capsys.readouterr().out
