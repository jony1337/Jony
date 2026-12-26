import json

import numpy as np

from test_piacteszt import mk
from trader.mintakereso import Panel, analyse, bh, conditions, leadlag, passed, describe_lead, run, search, shifted
from trader.piacteszt import Bars


def quiet(*_):
    pass


def world(m=8, n=4000, seed=0, plant=False, lead=False):
    rng = np.random.default_rng(seed)
    base = mk(n, seed=seed)
    common = rng.normal(0, 0.005, n)
    rs = [common + rng.normal(0, 0.008, n) for _ in range(m)]
    out = []
    for j, r in enumerate(rs):
        if plant:                                     # három eső nap után valódi felpattanás
            for i in range(4, n):
                if (r[i - 4:i - 1] < 0).all():
                    r[i] += 0.004
        if lead and j:                                # az első piacot a többi egy nap késéssel követi
            r[1:] += 0.35 * rs[0][:-1]
        c = 100 * np.exp(np.cumsum(r))
        o = np.r_[100.0, c[:-1]]
        out.append(Bars(f"M{j}", "index", base.t, o, np.maximum(o, c) * 1.002, np.minimum(o, c) * 0.998, c,
                        np.full(n, 0.00005), (0.0, 0.0)))
    return out


def test_conditions_do_not_see_the_future():
    for tf, step in (("D1", 86400), ("H1", 3600)):
        b = mk(1500, step)
        part = Bars(b.sym, b.cls, *(x[:1100] for x in (b.t, b.o, b.h, b.l, b.c, b.half)), b.swap)
        full, cut = conditions(b, tf), conditions(part, tf)
        for k in cut:
            assert (full[k][:1100] == cut[k]).all(), k


def test_random_markets_give_nothing():
    wins = 0
    for seed in range(4):
        P = Panel(world(seed=seed), "D1", (1, 5, 20))
        wins += len(analyse(P, "x", 2, quiet, np.random.default_rng(0))["nyertes"])
    assert wins <= 1


def test_planted_pattern_is_found():
    P = Panel(world(plant=True), "D1", (1, 5, 20))
    res = analyse(P, "x", 5, quiet, np.random.default_rng(0))
    top = [d for d in res["nyertes"] if "3 vagy több eső gyertya" in d["minta"] and d["irany"] == "fel" and d["tav"] == 1]
    assert top and res["megerositve"] > 5 * max(res["veletlen_atlag"], 1)


def test_leader_is_found_and_noise_is_not():
    P = Panel(world(lead=True), "D1", (1, 5))
    found, tried, _ = leadlag(P, [0], P.Y)
    assert {j for h, k, _, j, t, _ in found if h == 1 and k == 1 and t > 0} >= set(range(1, 8))
    d = describe_lead(P, 1, 1, 0, 1, 1)
    assert d["kapcsolat"] == "azonos irány" and d["t_zaro"] > 3
    Q = Panel(world(seed=5), "D1", (1, 5))
    assert len(leadlag(Q, [0, 1, 2], Q.Y)[0]) <= 1


def test_target_starts_after_the_signal():
    b = mk(600)
    P = Panel([b], "D1", (5,))
    i = 400
    assert P.R[5][i, 0] == b.o[i + 6] / b.o[i + 1] - 1


def test_bh():
    assert bh(np.array([0.001, 0.5, 0.9])) == 0.001
    assert bh(np.array([0.5, 0.6])) == -1.0


def test_run_writes_report(tmp_path):
    specs = {}
    for sym, cls in (("US500", "index"), ("EURUSD", "deviza-fo"), ("XAUUSD", "nemesfem")):
        for tf, step, n in (("D1", 86400, 2500), ("H1", 3600, 9000)):
            b = mk(n, step, len(specs), sd=0.01 if tf == "D1" else 0.002)
            np.savez(tmp_path / f"{sym}.{tf}.npz", t=b.t, o=b.o, h=b.h, l=b.l, c=b.c, spread=np.zeros(n))
        specs[sym] = {"cls": cls, "swap_mode": 0}
    (tmp_path / "specs.json").write_text(json.dumps(specs))
    res = run(tmp_path, n_null=2)
    assert "D1 vezeto-koveto" in res and (tmp_path / "mintak.txt").exists()
