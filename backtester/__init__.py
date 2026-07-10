"""Research-grade event-driven backtester.

The public package is intentionally small. Most users should compose the
module-level building blocks directly so the research protocol stays visible.
"""

from backtester.data import LookaheadBiasError, PointInTimeDataHandler
from backtester.engine import BacktestResult, EventDrivenBacktester
from backtester.execution import CommissionModel, ExecutionModel
from backtester.portfolio import Portfolio, PairsVolatilitySizer

__all__ = [
    "BacktestResult",
    "CommissionModel",
    "EventDrivenBacktester",
    "ExecutionModel",
    "LookaheadBiasError",
    "PairsVolatilitySizer",
    "PointInTimeDataHandler",
    "Portfolio",
]

