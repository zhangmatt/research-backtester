from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PairParams:
    x_symbol: str
    y_symbol: str
    alpha: float
    beta: float
    spread_mean: float
    spread_std: float
    spread_vol: float
    coint_pvalue: float
    fit_start: pd.Timestamp
    fit_end: pd.Timestamp
    lookahead: bool = False


def _ols_y_on_x(log_x: pd.Series, log_y: pd.Series) -> tuple[float, float]:
    x = np.column_stack([np.ones(len(log_x)), log_x.to_numpy(dtype=float)])
    y = log_y.to_numpy(dtype=float)
    alpha, beta = np.linalg.lstsq(x, y, rcond=None)[0]
    return float(alpha), float(beta)


def fit_engle_granger_pair(
    prices: pd.DataFrame,
    x_symbol: str,
    y_symbol: str,
    *,
    start: object | None = None,
    end: object | None = None,
    lookahead: bool = False,
) -> PairParams:
    """Fit an Engle-Granger pair model on an explicitly bounded sample."""

    sample = prices[[x_symbol, y_symbol]].dropna().sort_index()
    if start is not None:
        sample = sample.loc[sample.index >= pd.Timestamp(start)]
    if end is not None:
        sample = sample.loc[sample.index <= pd.Timestamp(end)]
    if len(sample) < 30:
        raise ValueError("at least 30 observations are required to fit a pair")
    if (sample <= 0).any().any():
        raise ValueError("pair fitting requires positive prices")

    log_x = np.log(sample[x_symbol])
    log_y = np.log(sample[y_symbol])
    alpha, beta = _ols_y_on_x(log_x, log_y)
    spread = log_y - alpha - beta * log_x
    spread_diff = spread.diff().dropna()

    try:
        from statsmodels.tsa.stattools import coint

        _stat, pvalue, _crit = coint(log_y, log_x)
    except Exception:
        pvalue = float("nan")

    return PairParams(
        x_symbol=x_symbol,
        y_symbol=y_symbol,
        alpha=alpha,
        beta=beta,
        spread_mean=float(spread.mean()),
        spread_std=float(spread.std(ddof=1)),
        spread_vol=float(spread_diff.std(ddof=1) * np.sqrt(252.0)),
        coint_pvalue=float(pvalue),
        fit_start=pd.Timestamp(sample.index[0]),
        fit_end=pd.Timestamp(sample.index[-1]),
        lookahead=lookahead,
    )


def fit_lookahead_pair(prices: pd.DataFrame, x_symbol: str, y_symbol: str) -> PairParams:
    """Deliberately broken full-sample fit used to quantify lookahead inflation."""

    return fit_engle_granger_pair(prices, x_symbol, y_symbol, lookahead=True)


def select_pair_by_cointegration(
    prices: pd.DataFrame,
    pairs: Iterable[tuple[str, str]],
    *,
    train_start: object | None = None,
    train_end: object | None = None,
) -> list[PairParams]:
    fits: list[PairParams] = []
    for x_symbol, y_symbol in pairs:
        try:
            fits.append(
                fit_engle_granger_pair(
                    prices,
                    x_symbol,
                    y_symbol,
                    start=train_start,
                    end=train_end,
                    lookahead=False,
                )
            )
        except ValueError:
            continue
    return sorted(fits, key=lambda fit: np.inf if np.isnan(fit.coint_pvalue) else fit.coint_pvalue)
