from __future__ import annotations

import pandas as pd

from backtester.data import PointInTimeDataHandler
from backtester.engine import EventDrivenBacktester
from backtester.events import MarketEvent, SignalEvent
from backtester.execution import CommissionModel, ExecutionModel
from backtester.portfolio import PairsVolatilitySizer, Portfolio


class OneShotStrategy:
    def __init__(self) -> None:
        self.sent = False

    def on_market_event(self, market_event: MarketEvent) -> list[SignalEvent]:
        if self.sent:
            return []
        self.sent = True
        return [
            SignalEvent(
                timestamp=market_event.timestamp,
                signal_type="PAIR_ENTER",
                pair=("X", "Y"),
                direction=1,
                hedge_ratio=1.0,
                spread_vol=0.02,
            )
        ]


def test_orders_from_one_bar_fill_on_next_bar() -> None:
    dates = pd.date_range("2024-01-01", periods=3, freq="D")
    data = {
        "X": pd.DataFrame({"close": [10.0, 10.0, 10.0], "volume": [1_000, 1_000, 1_000]}, index=dates),
        "Y": pd.DataFrame({"close": [20.0, 20.0, 20.0], "volume": [1_000, 1_000, 1_000]}, index=dates),
    }
    handler = PointInTimeDataHandler(data)
    portfolio = Portfolio(
        initial_cash=10_000.0,
        sizer=PairsVolatilitySizer(risk_budget=0.02, max_gross_exposure=1.0),
    )
    execution = ExecutionModel(commission_model=CommissionModel(bps=0.0), fixed_spread_bps=0.0, impact_coefficient=0.0)

    result = EventDrivenBacktester(handler, OneShotStrategy(), portfolio, execution).run()

    assert result.orders
    assert result.fills
    assert result.orders[0].timestamp == dates[0]
    assert result.fills[0].timestamp == dates[1]

