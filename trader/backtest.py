from __future__ import annotations

import math
from dataclasses import dataclass

from .broker.sim import SimBroker
from .config import Config
from .engine import Engine
from .models import Bar
from .risk import RiskManager
from .strategies import build_strategy


@dataclass
class BacktestResult:
    start_equity: float
    end_equity: float
    total_return: float
    buy_and_hold_return: float
    max_drawdown: float
    sharpe: float
    trades: int
    equity_curve: list[float]

    def summary(self) -> str:
        return (f"Kezdő tőke:        {self.start_equity:,.2f}\n"
                f"Záró tőke:         {self.end_equity:,.2f}\n"
                f"Hozam:             {self.total_return:+.2%}\n"
                f"Buy & hold hozam:  {self.buy_and_hold_return:+.2%}\n"
                f"Max. visszaesés:   {self.max_drawdown:.2%}\n"
                f"Sharpe (μ/σ·√N):  {self.sharpe:.2f}\n"
                f"Kötések száma:     {self.trades}")


def run_backtest(cfg: Config, data: dict[str, list[Bar]]) -> BacktestResult:
    broker = SimBroker(cfg.starting_cash, cfg.commission, cfg.slippage_bps)
    engine = Engine(broker, build_strategy(cfg.strategy.name, cfg.strategy.params), RiskManager(cfg.risk))

    times = sorted({b.time for series in data.values() for b in series})
    idx = {s: {b.time: i for i, b in enumerate(series)} for s, series in data.items()}
    curve: list[float] = []
    for t in times:
        window, fills = {}, {}
        for s, series in data.items():
            i = idx[s].get(t)
            if i is None or i == 0:
                continue
            # jelzés a t előtti lezárt gyertyákból, teljesülés a t gyertya nyitóárán
            window[s] = series[max(0, i - cfg.lookback_bars):i]
            fills[s] = series[i].open
        if window:
            engine.step(window, t, fill_prices=fills)
        broker.update_prices({s: series[idx[s][t]].close for s, series in data.items() if t in idx[s]})
        curve.append(broker.account().equity)

    rets = [b / a - 1 for a, b in zip(curve, curve[1:]) if a > 0]
    sharpe = 0.0
    if len(rets) > 1:
        mean = sum(rets) / len(rets)
        sd = math.sqrt(sum((r - mean) ** 2 for r in rets) / (len(rets) - 1))
        sharpe = mean / sd * math.sqrt(len(rets)) if sd > 0 else 0.0
    peak, mdd = -math.inf, 0.0
    for e in curve:
        peak = max(peak, e)
        mdd = max(mdd, 1 - e / peak)
    bh = [s[-1].close / s[0].close - 1 for s in data.values() if s]
    end = curve[-1] if curve else cfg.starting_cash
    return BacktestResult(cfg.starting_cash, end, end / cfg.starting_cash - 1,
                          sum(bh) / len(bh) if bh else 0.0, mdd, sharpe, len(broker.fills), curve)
