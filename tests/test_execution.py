from __future__ import annotations

import math

import pandas as pd

from backtester.events import Bar, OrderEvent
from backtester.execution import CommissionModel, ExecutionModel


def test_realized_trade_cost_matches_execution_model() -> None:
    bar = Bar(
        symbol="AAA",
        timestamp=pd.Timestamp("2024-01-02"),
        open=100.0,
        high=100.0,
        low=100.0,
        close=100.0,
        volume=10_000,
        spread_bps=10.0,
        volatility=0.02,
    )
    order = OrderEvent(timestamp=pd.Timestamp("2024-01-01"), symbol="AAA", quantity=100.0)
    model = ExecutionModel(
        commission_model=CommissionModel(bps=1.0, minimum=0.0),
        fixed_spread_bps=10.0,
        impact_coefficient=0.10,
        reference_notional=10_000.0,
    )

    fill = model.execute_order(order, bar)

    assert fill is not None
    expected_half_spread = 100.0 * 10.0 / 20_000.0
    expected_slippage = 100.0 * 0.10 * 0.02 * math.sqrt(1.0)
    expected_price = 100.0 + expected_half_spread + expected_slippage
    expected_commission = 100.0 * expected_price * 1.0 / 10_000.0
    assert fill.fill_price == expected_price
    assert fill.fill_price >= fill.mid_price
    assert fill.spread_cost == 100.0 * expected_half_spread
    assert fill.slippage_cost == 100.0 * expected_slippage
    assert fill.commission == expected_commission
    assert fill.explicit_cost == expected_commission + fill.spread_cost + fill.slippage_cost


def test_participation_cap_limits_fill_quantity() -> None:
    bar = Bar(
        symbol="AAA",
        timestamp=pd.Timestamp("2024-01-02"),
        open=100.0,
        high=100.0,
        low=100.0,
        close=100.0,
        volume=1_000,
    )
    order = OrderEvent(timestamp=pd.Timestamp("2024-01-01"), symbol="AAA", quantity=500.0)
    model = ExecutionModel(participation_cap=0.10)

    fill = model.execute_order(order, bar)

    assert fill is not None
    assert fill.quantity == 100.0

