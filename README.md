# Statistical-Arbitrage Backtester

Research-grade event-driven backtester for systematic mean-reversion experiments.
The priority is correctness: point-in-time data access, realistic costs, and
explicit tests for lookahead bias.

## What It Does

- Runs a market-event loop: market data -> strategy signal -> portfolio sizing
  -> orders -> fills.
- Trades a relative-value mean-reversion strategy using Engle-Granger pair
  fitting and spread z-scores.
- Models transaction costs with commission, spread cost, worse-than-mid fills,
  size/volatility-dependent slippage, and an optional participation cap.
- Reports Sharpe, Sharpe standard error, Sortino, max drawdown, hit rate,
  turnover, exposure, and PnL attribution.
- Runs a deliberately broken full-sample fit to quantify lookahead inflation.

## Structure

```text
src/backtester/data.py        point-in-time data handler
src/backtester/engine.py      event loop and next-bar execution
src/backtester/execution.py   commission, spread, slippage, participation cap
src/backtester/portfolio.py   capital accounting and inverse-vol sizing
src/backtester/cointegration.py  Engle-Granger fit and parameter estimates
src/backtester/strategy.py       spread z-score signal logic
src/backtester/evaluation.py  OOS metrics, attribution, lookahead audit
scripts/run_metrics.py        yfinance research report
tests/                        regression tests for bias, fills, sizing, metrics
```

## No-Lookahead Design

Strategies receive a `PointInTimeDataHandler`, not raw dataframes. The handler
owns the simulation clock and raises `LookaheadBiasError` if any request asks for
rows after the current event timestamp. Orders generated after observing bar
`t` are queued and can only fill on a later market event, so the strategy cannot
decide from a close and fill at that same close.

## Reproducing

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
make test
make metrics
```

`make test` is network-free. `make metrics` downloads yfinance prices and writes the report artifacts.

## Current Findings

The checked-in report spans 2014-01-02 to 2026-07-10, about 12.5 years, across
8 economically related candidate pairs. Only 2 of the 8 pass a 5% training-window
Engle-Granger threshold, so the repo does **not** honestly support calling all 8
pairs cointegrated.

The selected pair by training cointegration p-value is KO/PEP. Its honest OOS
Sharpe is `-0.578` with standard error `0.448`; it is not distinguishable from
zero and is negative after costs. Two pairs have positive OOS Sharpe, but both
are near zero and trade rarely.

The lookahead audit is useful precisely because it shows how full-sample fitting
can distort results. Across the 8-pair audit table, the largest lookahead Sharpe
inflation is `+1.542` on GS/MS.

The point is not that this pair strategy has edge. The framework makes weak or
mined edges fail loudly after costs, OOS testing, and bias checks.
