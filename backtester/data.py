from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

import pandas as pd

from backtester.events import Bar, MarketEvent


class LookaheadBiasError(RuntimeError):
    """Raised when a component requests data after the current event time."""


def _as_timestamp(value: object) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert(None)
    return ts


@dataclass
class PointInTimeDataHandler:
    """Data gateway that exposes only observations up to the event clock.

    The handler owns the simulation clock. Strategies receive a reference to
    this object, not raw dataframes, so any attempt to read beyond the current
    timestamp is caught in one place.
    """

    data: Mapping[str, pd.DataFrame]
    start: object | None = None
    end: object | None = None

    def __post_init__(self) -> None:
        self._data: dict[str, pd.DataFrame] = {
            symbol: self._standardize_frame(symbol, frame)
            for symbol, frame in self.data.items()
        }
        if not self._data:
            raise ValueError("PointInTimeDataHandler requires at least one symbol")

        timestamps: set[pd.Timestamp] = set()
        for frame in self._data.values():
            timestamps.update(frame.index)
        self._timestamps = sorted(timestamps)
        self._cursor = -1
        self.current_timestamp: pd.Timestamp | None = None

    def _standardize_frame(self, symbol: str, frame: pd.DataFrame) -> pd.DataFrame:
        if frame.empty:
            raise ValueError(f"{symbol} has no data")
        if "close" not in frame.columns:
            raise ValueError(f"{symbol} must include a close column")

        clean = frame.copy()
        clean.index = pd.DatetimeIndex([_as_timestamp(v) for v in clean.index])
        clean = clean.sort_index()
        clean = clean[~clean.index.duplicated(keep="last")]

        if self.start is not None:
            clean = clean.loc[clean.index >= _as_timestamp(self.start)]
        if self.end is not None:
            clean = clean.loc[clean.index <= _as_timestamp(self.end)]
        if clean.empty:
            raise ValueError(f"{symbol} has no rows after applying start/end")

        for column in ("open", "high", "low"):
            if column not in clean.columns:
                clean[column] = clean["close"]
        if "volume" not in clean.columns:
            clean["volume"] = pd.NA
        if "spread_bps" not in clean.columns:
            clean["spread_bps"] = pd.NA
        if "volatility" not in clean.columns:
            clean["volatility"] = pd.NA
        return clean

    def has_next(self) -> bool:
        return self._cursor + 1 < len(self._timestamps)

    def stream_next(self) -> MarketEvent:
        if not self.has_next():
            raise StopIteration("no more market events")

        self._cursor += 1
        self.current_timestamp = self._timestamps[self._cursor]
        bars = {
            symbol: self._row_to_bar(symbol, frame.loc[self.current_timestamp])
            for symbol, frame in self._data.items()
            if self.current_timestamp in frame.index
        }
        return MarketEvent(timestamp=self.current_timestamp, bars=bars)

    def _row_to_bar(self, symbol: str, row: pd.Series) -> Bar:
        assert self.current_timestamp is not None
        volume = None if pd.isna(row.get("volume")) else float(row.get("volume"))
        spread_bps = None if pd.isna(row.get("spread_bps")) else float(row.get("spread_bps"))
        volatility = None if pd.isna(row.get("volatility")) else float(row.get("volatility"))
        return Bar(
            symbol=symbol,
            timestamp=self.current_timestamp,
            open=float(row["open"]),
            high=float(row["high"]),
            low=float(row["low"]),
            close=float(row["close"]),
            volume=volume,
            spread_bps=spread_bps,
            volatility=volatility,
        )

    def _guard_no_future(self, end_time: object) -> pd.Timestamp:
        if self.current_timestamp is None:
            raise LookaheadBiasError("data requested before the first market event")
        end_ts = _as_timestamp(end_time)
        if end_ts > self.current_timestamp:
            raise LookaheadBiasError(
                f"future data requested: {end_ts} > current event time {self.current_timestamp}"
            )
        assert end_ts <= self.current_timestamp, "future data request escaped explicit guard"
        return end_ts

    def get_history(
        self,
        symbol: str,
        *,
        end_time: object | None = None,
        lookback: int | None = None,
        columns: Iterable[str] | None = None,
    ) -> pd.DataFrame:
        """Return a copy of data ending no later than the current event time."""

        if symbol not in self._data:
            raise KeyError(symbol)
        effective_end = self.current_timestamp if end_time is None else end_time
        end_ts = self._guard_no_future(effective_end)
        frame = self._data[symbol].loc[self._data[symbol].index <= end_ts]
        if lookback is not None:
            frame = frame.tail(lookback)
        if columns is not None:
            frame = frame.loc[:, list(columns)]
        return frame.copy()

    def get_latest_bar(self, symbol: str, *, end_time: object | None = None) -> Bar:
        history = self.get_history(symbol, end_time=end_time, lookback=1)
        if history.empty:
            raise KeyError(f"no bar available for {symbol}")
        timestamp = history.index[-1]
        current_before = self.current_timestamp
        self.current_timestamp = timestamp
        try:
            return self._row_to_bar(symbol, history.iloc[-1])
        finally:
            self.current_timestamp = current_before

    def current_prices(self, symbols: Iterable[str]) -> dict[str, float]:
        return {symbol: self.get_latest_bar(symbol).close for symbol in symbols}

