from datetime import date, datetime, timedelta, timezone

import pytest

from trader.backtest import run_backtest
from trader.broker.sim import SimBroker
from trader.config import Config, RiskConfig
from trader.data.synthetic import generate_bars
from trader.engine import Engine
from trader.indicators import rsi, sma
from trader.models import Account, Bar, Order, Position, Side, Target
from trader.risk import RiskManager
from trader.strategies import SmaCross, build_strategy

T0 = datetime(2026, 3, 2, 15, 0, tzinfo=timezone.utc)


def bars_from(closes, sym="X"):
    return [Bar(sym, T0 + timedelta(minutes=i), c, c, c, c, 1) for i, c in enumerate(closes)]


def test_indicators():
    assert sma([1, 2, 3, 4], 2) == 3.5
    assert sma([1], 2) is None
    assert rsi(list(range(1, 20))) == 100.0


def test_sma_cross_signals():
    s = SmaCross(fast=2, slow=4)
    assert s.target(bars_from([1, 2, 3, 4, 5]), False) is Target.LONG
    assert s.target(bars_from([5, 4, 3, 2, 1]), True) is Target.FLAT
    assert s.target(bars_from([1, 2]), False) is Target.HOLD


def test_build_strategy_unknown():
    with pytest.raises(ValueError):
        build_strategy("nincs ilyen")


def test_sim_broker_rejects_short_and_overspend():
    b = SimBroker(cash=1000)
    b.update_prices({"X": 100})
    assert b.submit(Order("X", Side.SELL, 1)).status == "rejected"
    assert b.submit(Order("X", Side.BUY, 11)).status == "rejected"
    assert b.submit(Order("X", Side.BUY, 5)).status == "filled"
    b.update_prices({"X": 110})
    assert b.account().equity == pytest.approx(1050)


def test_risk_position_sizing_and_limits():
    r = RiskManager(RiskConfig(max_position_pct=0.1, max_open_positions=1, min_cash_reserve_pct=0))
    acct = Account(cash=10_000, equity=10_000)
    r.new_cycle(date(2026, 1, 1), acct)
    o = r.plan_order("X", Target.LONG, acct, 99)
    assert o.side is Side.BUY and o.qty == 10
    full = Account(cash=9_000, equity=10_000, positions={"Y": Position("Y", 10, 100)})
    assert r.plan_order("X", Target.LONG, full, 99) is None  # max pozíciószám


def test_daily_loss_halts_buys_but_allows_exits():
    r = RiskManager(RiskConfig(max_daily_loss_pct=0.02))
    r.new_cycle(date(2026, 1, 1), Account(cash=10_000, equity=10_000))
    down = Account(cash=5_000, equity=9_700, positions={"X": Position("X", 50, 100)})
    r.new_cycle(date(2026, 1, 1), down)
    assert r.halted
    assert r.plan_order("Y", Target.LONG, down, 10) is None
    assert r.plan_order("X", Target.FLAT, down, 94).side is Side.SELL
    r.new_cycle(date(2026, 1, 2), down)  # új nap: újraindul
    assert not r.halted


def test_stop_loss_and_no_immediate_reentry():
    broker = SimBroker(cash=10_000)
    eng = Engine(broker, SmaCross(2, 3), RiskManager(RiskConfig(stop_loss_pct=0.05, max_position_pct=0.5)))
    rising = bars_from([10, 11, 12, 13])
    assert [o.side for o in eng.step({"X": rising}, T0)] == [Side.BUY]
    crash = bars_from([10, 11, 12, 13, 13.5, 14, 12])  # még mindig fast > slow, de -5%+ a belépőhöz képest
    orders = eng.step({"X": crash}, T0)
    assert orders[0].side is Side.SELL and "stop-loss" in orders[0].reason
    assert eng.step({"X": crash}, T0) == []  # nem vesz vissza azonnal


def test_backtest_runs_without_lookahead():
    cfg = Config(symbols=["A", "B"])
    data = {s: generate_bars(s, 400, seed=i, step=timedelta(days=1)) for i, s in enumerate(cfg.symbols)}
    res = run_backtest(cfg, data)
    assert len(res.equity_curve) == 400
    assert res.trades > 0
    assert 0 <= res.max_drawdown < 1
