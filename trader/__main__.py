from __future__ import annotations

import argparse
import logging
import sys

from .backtest import run_backtest
from .broker.sim import SimBroker
from .config import Config, load_config
from .data import SyntheticFeed, load_csv
from datetime import timedelta

from .data.synthetic import generate_bars
from .engine import Engine, LiveRunner
from .journal import Journal
from .risk import RiskManager
from .strategies import build_strategy


def _build_live(cfg: Config, journal: Journal):
    if cfg.mode == "sim":
        broker, feed = SimBroker(cfg.starting_cash, cfg.commission, cfg.slippage_bps), SyntheticFeed(cfg.symbols)
    elif cfg.mode == "mt5":
        from .broker.mt5 import MT5Broker, MT5Connection, MT5Feed
        conn = MT5Connection(cfg.mt5.login, cfg.mt5.server, cfg.mt5.path)
        broker = MT5Broker(conn, magic=cfg.mt5.magic, deviation=cfg.mt5.deviation)
        broker.symbols = list(cfg.symbols)
        feed = MT5Feed(conn, cfg.timeframe)
    else:
        from .broker.alpaca import AlpacaBroker, AlpacaFeed
        broker = AlpacaBroker(cfg.alpaca_key, cfg.alpaca_secret, live=cfg.mode == "alpaca-live")
        feed = AlpacaFeed(cfg.alpaca_key, cfg.alpaca_secret, cfg.timeframe)
    engine = Engine(broker, build_strategy(cfg.strategy.name, cfg.strategy.params), RiskManager(cfg.risk), journal)
    return engine, feed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="trader", description="Folyamatosan futó részvénykereskedő")
    ap.add_argument("-c", "--config", help="TOML konfigurációs fájl")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="folyamatos kereskedés indítása")
    run.add_argument("--cycles", type=int, help="ennyi ciklus után kilép (teszteléshez)")
    run.add_argument("--poll", type=int, help="ciklusidő másodpercben (felülírja a configot)")

    bt = sub.add_parser("backtest", help="stratégia tesztelése múltbeli adaton")
    bt.add_argument("--csv", nargs="*", default=[], help="CSV fájl(ok), a fájlnév a szimbólum")
    bt.add_argument("--synthetic", type=int, default=2000, help="szintetikus napi gyertyák száma, ha nincs CSV")

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    cfg = load_config(args.config)

    if args.cmd == "backtest":
        if not args.verbose:  # backtestben ne írjon ki minden kötést
            logging.getLogger("trader.engine").setLevel(logging.WARNING)
            logging.getLogger("trader.risk").setLevel(logging.WARNING)
        if args.csv:
            data = {}
            for path in args.csv:
                bars = load_csv(path)
                data[bars[0].symbol] = bars
        else:
            data = {s: generate_bars(s, args.synthetic, drift=0.0004, vol=0.015, seed=i, step=timedelta(days=1))
                    for i, s in enumerate(cfg.symbols)}
        print(run_backtest(cfg, data).summary())
        return 0

    if cfg.mode == "alpaca-live":
        logging.warning("*** ÉLES MÓD – VALÓDI PÉNZZEL KERESKEDIK ***")
    journal = Journal(cfg.db_path)
    engine = None
    try:
        try:
            engine, feed = _build_live(cfg, journal)
        except RuntimeError as e:  # MT5Error / AlpacaError: érthető üzenet traceback helyett
            logging.error("%s", e)
            return 1
        LiveRunner(engine, feed, cfg.symbols, cfg.lookback_bars, args.poll if args.poll is not None else cfg.poll_seconds,
                   cfg.kill_switch_file, journal).run(max_cycles=args.cycles)
    finally:
        if engine:
            engine.broker.close()
        journal.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
