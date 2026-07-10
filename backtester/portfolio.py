from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import pandas as pd

from backtester.events import FillEvent, MarketEvent, OrderEvent, SignalEvent


@dataclass(frozen=True)
class PairsVolatilitySizer:
    """Turn pair signals into dollar-neutral target weights.

    Gross exposure is inversely proportional to spread volatility and capped by
    available capital/leverage. This keeps sizing out of the strategy while
    preserving the relative-value risk logic.
    """

    risk_budget: float = 0.02
    max_gross_exposure: float = 1.0
    volatility_floor: float = 0.01

    def target_weights(self, signal: SignalEvent) -> dict[str, float]:
        x_symbol, y_symbol = signal.pair
        if signal.signal_type == "PAIR_EXIT":
            return {x_symbol: 0.0, y_symbol: 0.0}
        if signal.signal_type != "PAIR_ENTER":
            raise ValueError(f"unsupported signal type: {signal.signal_type}")
        if signal.direction not in (-1, 1):
            raise ValueError("PAIR_ENTER direction must be -1 or 1")

        beta = float(signal.hedge_ratio)
        gross = min(
            self.max_gross_exposure,
            self.risk_budget / max(float(signal.spread_vol), self.volatility_floor),
        )
        denominator = 1.0 + abs(beta)
        y_weight = signal.direction * gross / denominator
        x_weight = -signal.direction * beta * gross / denominator
        return {x_symbol: x_weight, y_symbol: y_weight}


@dataclass
class Portfolio:
    """Capital accounting and order generation.

    The portfolio never decides whether a pair is attractive; it only maps
    signals into capital-aware target holdings and accounts for fills/costs.
    """

    initial_cash: float
    sizer: PairsVolatilitySizer
    min_order_value: float = 1.0
    cash: float = field(init=False)
    positions: defaultdict[str, float] = field(default_factory=lambda: defaultdict(float))
    fills: list[FillEvent] = field(default_factory=list)
    equity_snapshots: list[dict[str, float | pd.Timestamp]] = field(default_factory=list)
    last_prices: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.cash = float(self.initial_cash)

    def equity(self, prices: dict[str, float] | None = None) -> float:
        marks = self.last_prices if prices is None else prices
        position_value = sum(quantity * marks.get(symbol, 0.0) for symbol, quantity in self.positions.items())
        return float(self.cash + position_value)

    def gross_exposure(self, prices: dict[str, float] | None = None) -> float:
        marks = self.last_prices if prices is None else prices
        return float(sum(abs(quantity * marks.get(symbol, 0.0)) for symbol, quantity in self.positions.items()))

    def on_signal(self, signal: SignalEvent, market_event: MarketEvent) -> list[OrderEvent]:
        prices = {symbol: bar.mid for symbol, bar in market_event.bars.items()}
        self.last_prices.update(prices)

        target_weights = self.sizer.target_weights(signal)
        gross_weight = sum(abs(weight) for weight in target_weights.values())
        if gross_weight > self.sizer.max_gross_exposure + 1e-12:
            scale = self.sizer.max_gross_exposure / gross_weight
            target_weights = {symbol: weight * scale for symbol, weight in target_weights.items()}

        equity = max(self.equity(prices), 0.0)
        orders: list[OrderEvent] = []
        for symbol, weight in target_weights.items():
            if symbol not in prices:
                continue
            target_notional = equity * weight
            target_quantity = target_notional / prices[symbol]
            delta_quantity = target_quantity - self.positions[symbol]
            if abs(delta_quantity * prices[symbol]) < self.min_order_value:
                continue
            orders.append(
                OrderEvent(
                    timestamp=signal.timestamp,
                    symbol=symbol,
                    quantity=float(delta_quantity),
                    reason=signal.signal_type,
                    metadata={"target_weight": float(weight), **signal.metadata},
                )
            )
        return orders

    def on_fill(self, fill: FillEvent) -> None:
        self.positions[fill.symbol] += fill.quantity
        self.cash -= fill.quantity * fill.fill_price
        self.cash -= fill.commission
        self.fills.append(fill)

    def mark_to_market(self, market_event: MarketEvent) -> None:
        self.last_prices.update({symbol: bar.mid for symbol, bar in market_event.bars.items()})
        equity = self.equity()
        gross = self.gross_exposure()
        self.equity_snapshots.append(
            {
                "timestamp": market_event.timestamp,
                "equity": equity,
                "cash": float(self.cash),
                "gross_exposure": gross,
                "exposure": 0.0 if equity == 0 else gross / abs(equity),
            }
        )

    def equity_curve(self) -> pd.DataFrame:
        if not self.equity_snapshots:
            return pd.DataFrame(columns=["equity", "cash", "gross_exposure", "exposure"])
        frame = pd.DataFrame(self.equity_snapshots).set_index("timestamp")
        return frame.sort_index()

