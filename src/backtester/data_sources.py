from __future__ import annotations

import pandas as pd


def _extract_close_prices(raw: pd.DataFrame, symbols: list[str]) -> pd.DataFrame:
    if raw.empty:
        return pd.DataFrame()

    if isinstance(raw.columns, pd.MultiIndex):
        if "Close" in raw.columns.get_level_values(0):
            closes = raw["Close"]
        elif "Adj Close" in raw.columns.get_level_values(0):
            closes = raw["Adj Close"]
        else:
            raise RuntimeError(f"could not find close prices in columns: {raw.columns}")
    else:
        column = "Close" if "Close" in raw.columns else "Adj Close"
        closes = raw[[column]].rename(columns={column: symbols[0]})

    if isinstance(closes, pd.Series):
        closes = closes.to_frame(name=symbols[0])
    closes = closes.loc[:, [symbol for symbol in symbols if symbol in closes.columns]]
    closes.index = pd.DatetimeIndex(closes.index).tz_localize(None)
    return closes.dropna(how="all").sort_index()


def download_yfinance_closes(symbols: list[str], *, start: str, end: str | None = None) -> pd.DataFrame:
    """Download adjusted daily closes from yfinance.

    yfinance is kept behind this small adapter so the research engine does not
    depend on a vendor-specific dataframe shape.
    """

    try:
        import yfinance as yf
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "yfinance is required for real-data metrics. Install project dependencies or run "
            "`python3 -m pip install yfinance`."
        ) from exc

    raw = yf.download(symbols, start=start, end=end, auto_adjust=True, progress=False, group_by="column", threads=True)
    closes = _extract_close_prices(raw, symbols)

    missing = [symbol for symbol in symbols if symbol not in closes.columns]
    if missing:
        retry_raw = yf.download(symbols, start=start, end=end, auto_adjust=True, progress=False, group_by="column", threads=False)
        retry_closes = _extract_close_prices(retry_raw, symbols)
        for symbol in missing:
            if symbol in retry_closes.columns:
                closes = closes.join(retry_closes[[symbol]], how="outer") if not closes.empty else retry_closes[[symbol]]
        missing = [symbol for symbol in symbols if symbol not in closes.columns]
    if len(missing) == len(symbols):
        raise RuntimeError("yfinance returned no close data for the requested basket; provider may be rate-limited")

    for symbol in missing:
        retry_raw = yf.download(symbol, start=start, end=end, auto_adjust=True, progress=False, group_by="column", threads=False)
        retry_close = _extract_close_prices(retry_raw, [symbol])
        if symbol in retry_close.columns:
            closes = closes.join(retry_close[[symbol]], how="outer") if not closes.empty else retry_close[[symbol]]

    still_missing = [symbol for symbol in symbols if symbol not in closes.columns]
    if still_missing:
        raise RuntimeError(f"yfinance returned no close data for: {still_missing}")
    return closes.loc[:, symbols].dropna(how="all").sort_index()
