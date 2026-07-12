from __future__ import annotations

import numpy as np
import pandas as pd

from backtester.cointegration import PairParams
from backtester.data import PointInTimeDataHandler
from backtester.events import MarketEvent, SignalEvent


class PairsMeanReversionStrategy:
    """Z-score mean reversion strategy for a pre-fitted pair.

    The strategy reads prices only through ``PointInTimeDataHandler``. Its
    fitted parameters are immutable inputs from the research protocol.
    """

    def __init__(
        self,
        data_handler: PointInTimeDataHandler,
        params: PairParams,
        *,
        entry_z: float = 2.0,
        exit_z: float = 0.5,
    ) -> None:
        if params.spread_std <= 0:
            raise ValueError("spread_std must be positive")
        self.data_handler = data_handler
        self.params = params
        self.entry_z = float(entry_z)
        self.exit_z = float(exit_z)
        self.current_direction = 0

    def on_market_event(self, market_event: MarketEvent) -> list[SignalEvent]:
        x_symbol = self.params.x_symbol
        y_symbol = self.params.y_symbol
        if x_symbol not in market_event.bars or y_symbol not in market_event.bars:
            return []

        x_price = self._latest_close(x_symbol, market_event.timestamp)
        y_price = self._latest_close(y_symbol, market_event.timestamp)
        spread = np.log(y_price) - self.params.alpha - self.params.beta * np.log(x_price)
        zscore = (spread - self.params.spread_mean) / self.params.spread_std

        metadata = {
            "zscore": float(zscore),
            "spread": float(spread),
            "lookahead": self.params.lookahead,
            "fit_start": str(self.params.fit_start.date()),
            "fit_end": str(self.params.fit_end.date()),
        }

        if self.current_direction == 0:
            if zscore <= -self.entry_z:
                self.current_direction = 1
                return [self._signal(market_event.timestamp, "PAIR_ENTER", 1, metadata)]
            if zscore >= self.entry_z:
                self.current_direction = -1
                return [self._signal(market_event.timestamp, "PAIR_ENTER", -1, metadata)]
            return []

        if abs(zscore) <= self.exit_z:
            self.current_direction = 0
            return [self._signal(market_event.timestamp, "PAIR_EXIT", 0, metadata)]
        return []

    def _latest_close(self, symbol: str, timestamp: pd.Timestamp) -> float:
        history = self.data_handler.get_history(symbol, end_time=timestamp, lookback=1, columns=["close"])
        if history.empty:
            raise KeyError(f"no point-in-time close for {symbol} at {timestamp}")
        return float(history["close"].iloc[-1])

    def _signal(
        self,
        timestamp: pd.Timestamp,
        signal_type: str,
        direction: int,
        metadata: dict[str, object],
    ) -> SignalEvent:
        return SignalEvent(
            timestamp=timestamp,
            signal_type=signal_type,
            pair=(self.params.x_symbol, self.params.y_symbol),
            direction=direction,
            hedge_ratio=self.params.beta,
            spread_vol=self.params.spread_vol,
            metadata=dict(metadata),
        )
