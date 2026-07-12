from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from backtester.data import PointInTimeDataHandler
from backtester.events import FillEvent, OrderEvent
from backtester.execution import ExecutionModel
from backtester.portfolio import Portfolio


@dataclass
class BacktestResult:
    equity_curve: pd.DataFrame
    fills: list[FillEvent]
    orders: list[OrderEvent]
    pending_orders: list[OrderEvent]
    portfolio: Portfolio


@dataclass
class EventDrivenBacktester:
    """Market event loop with next-bar order execution.

    For bar data, a signal formed from bar ``t`` cannot be filled at the same
    bar's close. Orders generated after observing ``t`` are queued and filled
    against the next market event where the symbol is present.
    """

    data_handler: PointInTimeDataHandler
    strategy: object
    portfolio: Portfolio
    execution_model: ExecutionModel

    def run(self) -> BacktestResult:
        pending_orders: list[OrderEvent] = []
        all_orders: list[OrderEvent] = []

        while self.data_handler.has_next():
            market_event = self.data_handler.stream_next()

            pending_orders = self._execute_pending_orders(pending_orders, market_event)
            self.portfolio.mark_to_market(market_event)

            signals = self.strategy.on_market_event(market_event)
            for signal in signals:
                orders = self.portfolio.on_signal(signal, market_event)
                all_orders.extend(orders)
                pending_orders.extend(orders)

        return BacktestResult(
            equity_curve=self.portfolio.equity_curve(),
            fills=list(self.portfolio.fills),
            orders=all_orders,
            pending_orders=pending_orders,
            portfolio=self.portfolio,
        )

    def _execute_pending_orders(self, orders: list[OrderEvent], market_event) -> list[OrderEvent]:
        still_pending: list[OrderEvent] = []
        for order in orders:
            bar = market_event.bars.get(order.symbol)
            if bar is None:
                still_pending.append(order)
                continue
            fill = self.execution_model.execute_order(order, bar)
            if fill is None:
                still_pending.append(order)
                continue
            self.portfolio.on_fill(fill)
            requested = float(fill.metadata.get("requested_quantity", fill.quantity))
            if abs(fill.quantity) + 1e-12 < abs(requested):
                remaining = requested - fill.quantity
                still_pending.append(
                    OrderEvent(
                        timestamp=order.timestamp,
                        symbol=order.symbol,
                        quantity=remaining,
                        reason=order.reason,
                        metadata=order.metadata,
                    )
                )
        return still_pending

