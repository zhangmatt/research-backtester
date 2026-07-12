from __future__ import annotations

import pandas as pd
import pytest

from backtester.data import LookaheadBiasError, PointInTimeDataHandler


def test_handler_exposes_only_current_and_past_rows() -> None:
    dates = pd.date_range("2024-01-01", periods=3, freq="D")
    handler = PointInTimeDataHandler({"AAA": pd.DataFrame({"close": [10.0, 11.0, 12.0]}, index=dates)})

    event = handler.stream_next()

    history = handler.get_history("AAA")
    assert event.timestamp == dates[0]
    assert list(history.index) == [dates[0]]

    with pytest.raises(LookaheadBiasError):
        handler.get_history("AAA", end_time=dates[1])


def test_handler_rejects_data_access_before_clock_starts() -> None:
    dates = pd.date_range("2024-01-01", periods=2, freq="D")
    handler = PointInTimeDataHandler({"AAA": pd.DataFrame({"close": [10.0, 11.0]}, index=dates)})

    with pytest.raises(LookaheadBiasError):
        handler.get_history("AAA")

