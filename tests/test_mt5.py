from datetime import datetime, timezone
from types import SimpleNamespace as NS

import pytest

from trader.broker.mt5 import MT5Broker, MT5Connection, MT5Error, MT5Feed
from trader.config import RiskConfig
from trader.engine import Engine
from trader.models import Order, Side
from trader.risk import RiskManager
from trader.strategies import SmaCross

from fake_mt5 import FakeMT5


@pytest.fixture
def mt5():
    return FakeMT5()


def make(mt5, **kw):
    conn = MT5Connection(mt5_module=mt5)
    b = MT5Broker(conn, **kw)
    b.symbols = ["EURUSD", "US500"]
    return conn, b


def test_real_account_needs_explicit_permission(monkeypatch):
    monkeypatch.delenv("TRADER_ALLOW_LIVE", raising=False)
    with pytest.raises(MT5Error):
        make(FakeMT5(real=True))
    monkeypatch.setenv("TRADER_ALLOW_LIVE", "yes")
    make(FakeMT5(real=True))


def test_lot_sizing_respects_step_and_min(mt5):
    _, b = make(mt5)
    assert b.size("EURUSD", 1_000, 1.1) == 0.0          # 0.009 lot < 0.01 min
    assert b.size("EURUSD", 12_345, 1.1) == 0.11
    assert b.size("US500", 1_000, 5000) == 0.2
    with pytest.raises(MT5Error):
        b.size("NINCS", 1000, 1)


def test_buy_then_close_only_own_positions(mt5):
    _, b = make(mt5, magic=42)
    mt5.positions.append(NS(ticket=1, symbol="EURUSD", type=0, volume=1.0, price_open=1.0, magic=999))  # kézi kötés
    assert b.submit(Order("EURUSD", Side.BUY, 0.05)).status == "filled"
    assert b.submit(Order("EURUSD", Side.BUY, 0.03)).status == "filled"
    acct = b.account()
    assert acct.positions["EURUSD"].qty == pytest.approx(0.08)
    sell = b.submit(Order("EURUSD", Side.SELL, 0.08))
    assert sell.status == "filled"
    assert [p.magic for p in mt5.positions] == [999]   # a kézi pozíció érintetlen
    assert all(r["position"] != 1 for r in mt5.requests if "position" in r)


def test_market_open_detection(mt5, monkeypatch):
    _, b = make(mt5, max_tick_age_s=60)
    clock = [1000.0]
    monkeypatch.setattr("trader.broker.mt5.time.monotonic", lambda: clock[0])
    assert not b.is_market_open()          # első észlelés: még nem dönt
    mt5.tick_time += 1
    assert b.is_market_open()              # változott a jegyzés
    clock[0] += 30
    assert b.is_market_open()              # még friss
    clock[0] += 100
    assert not b.is_market_open()          # régóta nincs új tick -> zárva


def test_feed_and_engine_end_to_end(mt5):
    conn, b = make(mt5)
    feed = MT5Feed(conn, "1Min")
    bars = feed.latest_bars(["EURUSD", "US500"], 60)
    assert len(bars["EURUSD"]) == 60 and bars["EURUSD"][-1].close > bars["EURUSD"][0].close
    eng = Engine(b, SmaCross(5, 20), RiskManager(RiskConfig(max_position_pct=0.5)))
    orders = eng.step(bars, datetime.now(timezone.utc))
    assert {o.symbol for o in orders} == {"EURUSD", "US500"}
    assert all(o.side is Side.BUY and o.status == "filled" for o in orders)


def test_history_and_csv_roundtrip(mt5, tmp_path, monkeypatch):
    from trader.broker.mt5 import save_csv
    from trader.data import load_csv
    monkeypatch.setattr("trader.broker.mt5.time.sleep", lambda s: None)
    conn = MT5Connection(mt5_module=mt5)
    data = MT5Feed(conn, "15Min").history(["EURUSD", "US500"], 300)
    assert {len(v) for v in data.values()} == {300}
    save_csv(data["EURUSD"], tmp_path / "EURUSD.csv")
    back = load_csv(tmp_path / "EURUSD.csv")
    assert back[-1].close == pytest.approx(data["EURUSD"][-1].close) and back[0].time == data["EURUSD"][0].time


def test_cli_backtest_mt5(mt5, monkeypatch, capsys, tmp_path):
    import trader.broker.mt5 as m
    from trader.__main__ import main
    monkeypatch.setattr(m, "_import_mt5", lambda: mt5)
    monkeypatch.setattr("trader.broker.mt5.time.sleep", lambda s: None)
    cfg = tmp_path / "c.toml"
    cfg.write_text('mode = "mt5"\nsymbols = ["EURUSD", "US500"]\ntimeframe = "15Min"\n')
    assert main(["-c", str(cfg), "backtest", "--mt5", "--bars", "400", "--compare", "--save-csv", str(tmp_path / "d")]) == 0
    out = capsys.readouterr().out
    assert "EURUSD: 400 gyertya" in out and "=== rsi_reversion ===" in out and "=== sma_cross ===" in out
    assert (tmp_path / "d" / "US500.csv").exists()
