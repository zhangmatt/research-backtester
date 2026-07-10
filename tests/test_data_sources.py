from __future__ import annotations

import pandas as pd

from backtester.data_sources import _extract_close_prices


def test_extract_close_prices_from_multi_symbol_yfinance_shape() -> None:
    dates = pd.date_range("2024-01-01", periods=2, freq="D")
    raw = pd.DataFrame(
        {
            ("Close", "AAA"): [10.0, 11.0],
            ("Close", "BBB"): [20.0, 21.0],
            ("Open", "AAA"): [9.0, 10.0],
            ("Open", "BBB"): [19.0, 20.0],
        },
        index=dates,
    )

    closes = _extract_close_prices(raw, ["AAA", "BBB"])

    assert list(closes.columns) == ["AAA", "BBB"]
    assert closes.loc[dates[0], "AAA"] == 10.0
    assert closes.loc[dates[1], "BBB"] == 21.0


def test_extract_close_prices_from_single_symbol_yfinance_shape() -> None:
    dates = pd.date_range("2024-01-01", periods=2, freq="D")
    raw = pd.DataFrame({"Close": [10.0, 11.0], "Open": [9.0, 10.0]}, index=dates)

    closes = _extract_close_prices(raw, ["AAA"])

    assert list(closes.columns) == ["AAA"]
    assert closes["AAA"].tolist() == [10.0, 11.0]
