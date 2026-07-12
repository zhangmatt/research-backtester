from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class Bar:
    """Point-in-time bar visible to the strategy at ``timestamp``.

    ``close`` is treated as the observable mid/reference price for that event.
    Realistic execution costs are layered on by the execution model rather than
    hidden in the data handler, so tests can verify the cost math directly.
    """

    symbol: str
    timestamp: pd.Timestamp
    open: float
    high: float
    low: float
    close: float
    volume: float | None = None
    spread_bps: float | None = None
    volatility: float | None = None

    @property
    def mid(self) -> float:
        return float(self.close)


@dataclass(frozen=True)
class MarketEvent:
    timestamp: pd.Timestamp
    bars: dict[str, Bar]


@dataclass(frozen=True)
class SignalEvent:
    """Strategy output.

    Pair strategies emit direction and hedge-ratio information only. The
    portfolio/sizer turns that into capital-aware orders, which keeps signal
    generation separate from sizing and execution.
    """

    timestamp: pd.Timestamp
    signal_type: str
    pair: tuple[str, str]
    direction: int
    hedge_ratio: float
    spread_vol: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class OrderEvent:
    timestamp: pd.Timestamp
    symbol: str
    quantity: float
    reason: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def side(self) -> str:
        if self.quantity > 0:
            return "BUY"
        if self.quantity < 0:
            return "SELL"
        return "FLAT"


@dataclass(frozen=True)
class FillEvent:
    timestamp: pd.Timestamp
    symbol: str
    quantity: float
    fill_price: float
    mid_price: float
    commission: float
    spread_cost: float
    slippage_cost: float
    order_timestamp: pd.Timestamp
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def notional(self) -> float:
        return abs(float(self.quantity) * float(self.fill_price))

    @property
    def explicit_cost(self) -> float:
        return float(self.commission + self.spread_cost + self.slippage_cost)

