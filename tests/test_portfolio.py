from __future__ import annotations

import pandas as pd

from backtester.events import Bar, MarketEvent, SignalEvent
from backtester.portfolio import PairsVolatilitySizer, Portfolio


def test_pair_sizing_respects_capital_gross_exposure_cap() -> None:
    timestamp = pd.Timestamp("2024-01-02")
    market = MarketEvent(
        timestamp=timestamp,
        bars={
            "X": Bar("X", timestamp, 50.0, 50.0, 50.0, 50.0),
            "Y": Bar("Y", timestamp, 100.0, 100.0, 100.0, 100.0),
        },
    )
    signal = SignalEvent(
        timestamp=timestamp,
        signal_type="PAIR_ENTER",
        pair=("X", "Y"),
        direction=1,
        hedge_ratio=1.2,
        spread_vol=0.001,
    )
    portfolio = Portfolio(
        initial_cash=100_000.0,
        sizer=PairsVolatilitySizer(risk_budget=1.0, max_gross_exposure=0.50),
    )

    orders = portfolio.on_signal(signal, market)

    gross_order_notional = sum(abs(order.quantity * market.bars[order.symbol].mid) for order in orders)
    assert gross_order_notional <= 50_000.0 + 1e-9

