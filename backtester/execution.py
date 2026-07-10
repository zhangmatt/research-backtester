from __future__ import annotations

from dataclasses import dataclass, field
from math import sqrt

from backtester.events import Bar, FillEvent, OrderEvent


@dataclass(frozen=True)
class CommissionModel:
    """Linear commission model with a per-trade floor."""

    bps: float = 0.5
    per_share: float = 0.0
    minimum: float = 0.0

    def calculate(self, quantity: float, price: float) -> float:
        notional = abs(float(quantity) * float(price))
        commission = notional * self.bps / 10_000.0 + abs(float(quantity)) * self.per_share
        return max(float(self.minimum), float(commission))


@dataclass
class ExecutionModel:
    """Realistic bar-level fill model.

    Orders are filled at a price worse than the observable mid. The price impact
    term scales with volatility and square-root order size, a common research
    approximation that is transparent enough to test.
    """

    commission_model: CommissionModel = field(default_factory=CommissionModel)
    fixed_spread_bps: float = 2.0
    impact_coefficient: float = 0.10
    reference_notional: float = 1_000_000.0
    participation_cap: float | None = None

    def execute_order(self, order: OrderEvent, bar: Bar) -> FillEvent | None:
        if order.quantity == 0:
            return None

        fill_quantity = self._participation_limited_quantity(order.quantity, bar)
        if fill_quantity == 0:
            return None

        mid = float(bar.mid)
        spread_bps = self.fixed_spread_bps if bar.spread_bps is None else float(bar.spread_bps)
        half_spread = mid * spread_bps / 20_000.0
        volatility = 0.0 if bar.volatility is None else max(float(bar.volatility), 0.0)
        size_ratio = abs(fill_quantity) * mid / max(float(self.reference_notional), 1.0)
        slippage = mid * self.impact_coefficient * volatility * sqrt(max(size_ratio, 0.0))

        side_sign = 1.0 if fill_quantity > 0 else -1.0
        fill_price = mid + side_sign * (half_spread + slippage)
        if fill_quantity > 0:
            assert fill_price >= mid, "buy fill must be worse than or equal to mid"
        else:
            assert fill_price <= mid, "sell fill must be worse than or equal to mid"

        commission = self.commission_model.calculate(fill_quantity, fill_price)
        return FillEvent(
            timestamp=bar.timestamp,
            symbol=order.symbol,
            quantity=float(fill_quantity),
            fill_price=float(fill_price),
            mid_price=mid,
            commission=commission,
            spread_cost=abs(fill_quantity) * half_spread,
            slippage_cost=abs(fill_quantity) * slippage,
            order_timestamp=order.timestamp,
            metadata={
                "requested_quantity": float(order.quantity),
                "spread_bps": spread_bps,
                "volatility": volatility,
                "reference_notional": self.reference_notional,
            },
        )

    def _participation_limited_quantity(self, quantity: float, bar: Bar) -> float:
        if self.participation_cap is None or bar.volume is None:
            return float(quantity)
        if not 0 < self.participation_cap <= 1:
            raise ValueError("participation_cap must be in (0, 1]")
        max_quantity = float(bar.volume) * self.participation_cap
        signed = 1.0 if quantity > 0 else -1.0
        return signed * min(abs(float(quantity)), max_quantity)

