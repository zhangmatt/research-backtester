from __future__ import annotations

import numpy as np
import pandas as pd

from backtester.evaluation import (
    all_pairs_metrics_table,
    audit_lookahead_fit,
    resume_metrics_block,
    run_pair_oos_backtest,
)
from backtester.cointegration import fit_engle_granger_pair, fit_lookahead_pair


def synthetic_pair_prices() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2020-01-01", periods=260)
    x_log = np.cumsum(rng.normal(0.0002, 0.01, len(dates))) + np.log(100.0)
    spread = np.zeros(len(dates))
    for i in range(1, len(dates)):
        spread[i] = 0.90 * spread[i - 1] + rng.normal(0.0, 0.01)
    y_log = 0.20 + 0.95 * x_log + spread
    return pd.DataFrame({"X": np.exp(x_log), "Y": np.exp(y_log)}, index=dates)


def test_correct_fit_is_bounded_to_train_and_broken_fit_uses_full_sample() -> None:
    prices = synthetic_pair_prices()
    train_end = prices.index[149]

    correct = fit_engle_granger_pair(prices, "X", "Y", end=train_end)
    broken = fit_lookahead_pair(prices, "X", "Y")

    assert correct.fit_end == train_end
    assert broken.fit_end == prices.index[-1]
    assert broken.lookahead is True


def test_oos_and_lookahead_evaluations_produce_comparable_metrics_block() -> None:
    prices = synthetic_pair_prices()

    correct = run_pair_oos_backtest(prices, ("X", "Y"), train_fraction=0.6, lookahead=False, pairs_tested=4)
    broken = run_pair_oos_backtest(prices, ("X", "Y"), train_fraction=0.6, lookahead=True, pairs_tested=4)
    block = resume_metrics_block(
        correct,
        broken,
        instruments=["X", "Y"],
        data_start=prices.index[0],
        data_end=prices.index[-1],
    )

    assert "RESUME_METRICS" in block
    assert "Lookahead-inflated Sharpe" in block
    assert correct.params.lookahead is False
    assert broken.params.lookahead is True


def test_lookahead_audit_proves_broken_fit_uses_oos_rows() -> None:
    prices = synthetic_pair_prices()

    correct = run_pair_oos_backtest(prices, ("X", "Y"), train_fraction=0.6, lookahead=False, pairs_tested=4)
    broken = run_pair_oos_backtest(prices, ("X", "Y"), train_fraction=0.6, lookahead=True, pairs_tested=4)
    audit = audit_lookahead_fit(correct, broken, prices)

    assert audit.is_leaking_future is True
    assert audit.honest_fit_end == correct.train_end
    assert audit.lookahead_fit_end == prices.index[-1]
    assert audit.leaked_observations == len(prices.loc[prices.index > correct.train_end])
    assert audit.beta_delta != 0.0


def test_all_pairs_table_reports_each_pair() -> None:
    prices = synthetic_pair_prices()
    correct = run_pair_oos_backtest(prices, ("X", "Y"), train_fraction=0.6, lookahead=False, pairs_tested=1)
    broken = run_pair_oos_backtest(prices, ("X", "Y"), train_fraction=0.6, lookahead=True, pairs_tested=1)

    table = all_pairs_metrics_table([(correct, broken)])

    assert "| X/Y |" in table
    assert "Honest OOS Sharpe" in table
