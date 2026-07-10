# Research-Grade Event-Driven Backtester

This repository is a correctness-first Python backtester for buy-side research.
The goal is to validate research mechanics under realistic constraints, not to
make a weak strategy look good. The core design choice is event-driven
simulation rather than vectorized shortcutting: a strategy receives one market
event at a time and can only ask the data handler for information available at
the current event timestamp.

The current strategy module is a relative-value mean-reversion pair trade. The
empirical result is deliberately reported honestly: in the tested large-cap and
ETF pair basket, most pairs do not show an exploitable after-cost edge, and the
few positive OOS Sharpe values are economically/statistically weak.

## What This Demonstrates

- Event-driven simulation with market events, strategy signals, portfolio
  sizing, orders, and execution fills separated by module.
- Structural no-lookahead controls: strategies cannot access future rows, and
  bar signals are filled on the next bar.
- Realistic execution assumptions: worse-than-mid fills, commission, spread,
  volatility/size-dependent slippage, and optional participation caps.
- Proper research protocol: train/test split, full all-pair reporting,
  multiple-testing adjustment, and explicit comparison to a deliberately broken
  lookahead implementation.
- Reproducible resume metrics: `make metrics` writes a `RESUME_METRICS` block,
  all-pair CSV, and comparison plot.

## Quickstart

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[dev]"
make test
make metrics
```

`make test` is network-free. `make metrics` downloads daily adjusted prices from
yfinance, so the exact latest report may move as market data updates.

## Architecture

`backtester.events`

- Defines the event contract: `MarketEvent -> SignalEvent -> OrderEvent -> FillEvent`.
- `Bar.close` is treated as the observable mid/reference price for that market
  event. Execution costs are not hidden in the data.

`backtester.data`

- `PointInTimeDataHandler` owns the simulation clock.
- Strategies get this handler, not raw dataframes.
- `get_history()` and `get_latest_bar()` raise `LookaheadBiasError` if a request
  asks for data after the current timestamp. There is also an internal assert
  after the explicit guard.

`backtester.engine`

- Runs an event loop over market events.
- Uses next-bar execution for bar data. A strategy may observe bar `t`, but any
  order it creates is queued and filled no earlier than the next market event.
  This prevents the common hidden bias of deciding from a close and filling at
  that same close.

`backtester.pairs`

- Fits an Engle-Granger pair model on an explicitly bounded training window:
  `log(Y) = alpha + beta * log(X) + spread`.
- Trades z-score mean reversion on the spread.
- Provides `fit_lookahead_pair()`, a deliberately broken full-sample fit used
  only to quantify lookahead inflation. The metrics script audits this broken
  path by reporting the honest fit end, broken fit end, and number of OOS rows
  leaked into the broken fit.

`backtester.portfolio`

- Converts pair signals into orders.
- `PairsVolatilitySizer` uses inverse spread volatility and caps gross exposure
  by capital/leverage. The strategy decides direction; the portfolio decides
  size.

`backtester.execution`

- Fills are always worse than the mid:
  - buy price = mid + half-spread + slippage
  - sell price = mid - half-spread - slippage
- Commission is linear in notional plus optional per-share cost and a minimum.
- Slippage scales with volatility and square-root order size:
  `mid * impact_coefficient * volatility * sqrt(order_notional / reference_notional)`.
- Optional participation cap limits filled quantity to a fraction of bar volume.

`backtester.evaluation`

- Splits data into train and unseen test windows.
- Fits parameters only on train for the honest result.
- Runs both honest and broken lookahead variants through the same event-driven
  execution path.
- Reports Sharpe, Sharpe standard error, Sortino, max drawdown, hit rate,
  turnover, exposure, PnL attribution, and a deflated-Sharpe probability when
  multiple pairs were tested.
- Reports every fixed candidate pair, not only the best-looking one.

## No-Lookahead Guarantees

The framework enforces no-lookahead structurally in three places:

1. The data handler advances a single event clock and refuses future reads.
2. Strategies receive a data-handler interface, never the full research
   dataframe.
3. Bar-data orders are filled on the next market event, not on the bar that
   generated the signal.

The broken lookahead pair fit is intentionally isolated and labeled. It does not
weaken the event loop; it demonstrates how much a researcher can inflate or
distort results by fitting parameters on the full sample before trading the test
period. The inflation is not guaranteed to be positive for every pair; the audit
verifies the leak itself, and the all-pair table shows the realized impact.

## Out-of-Sample Protocol

The default metrics script:

1. Downloads free daily data with yfinance.
2. Tests a fixed list of 8 candidate pairs.
3. Fits each pair honestly on the train window and trades only unseen test data.
4. Runs the deliberately broken full-sample fit on the same test window.
5. Selects the lowest training Engle-Granger p-value only for the comparison
   plot, not for hiding the other results.
6. Writes a `RESUME_METRICS` block, a lookahead audit, and an all-pair table to
   `metrics.md`.

Candidate pairs are fixed in `scripts/run_metrics.py`, and the report states how
many were tested. The deflated-Sharpe probability is included to acknowledge
multiple testing. This does not make data mining disappear; it makes the mining
count explicit.

## Current Honest Finding

The latest generated report over 2014-01-02 through 2026-07-09 tested:

- KO/PEP
- XOM/CVX
- MA/V
- HD/LOW
- JPM/BAC
- GS/MS
- EWA/EWC
- GLD/SLV

Two pairs had positive OOS Sharpe, but both were near zero and had only two
fills:

- HD/LOW: `0.029`
- GLD/SLV: `0.016`

The train-selected pair, KO/PEP, had OOS Sharpe `-0.559` with standard error
`0.448`, so it is not distinguishable from zero and is negative after costs. The
right conclusion is that this fixed pair strategy did not find a robust
exploitable edge. The framework is useful because it makes that failure visible
instead of smoothing it away.

## Correct vs Lookahead Comparison

Run:

```bash
make metrics
```

The script writes:

- `metrics.md`
- `artifacts/correct_vs_lookahead.png`
- `artifacts/all_pairs_metrics.csv`

![Correct OOS vs lookahead-inflated comparison](artifacts/correct_vs_lookahead.png)

The important comparison numbers are the honest out-of-sample Sharpe, the
lookahead Sharpe, and the all-pair table. In the latest run, KO/PEP did not show
large lookahead inflation, but several other pairs did. That is expected: a
full-sample fit leaks future information, but whether it helps a specific pair
depends on how the relationship shifted in the OOS period.

## Testing

Run:

```bash
make test
```

Covered behavior:

- Future data requests raise `LookaheadBiasError`.
- Orders generated from bar `t` fill on bar `t+1`.
- Execution cost equals commission plus spread plus size-dependent slippage.
- Participation caps limit fills.
- Portfolio sizing respects gross exposure limits.
- Correct train-only pair fitting is distinct from the broken full-sample fit.
- The lookahead audit proves the broken fit includes OOS rows.
- The all-pair report includes every evaluated pair.

## Dependencies

Core research dependencies are declared in `pyproject.toml`:

- numpy
- pandas
- statsmodels
- scipy
- matplotlib
- yfinance
- pytest for tests

Install them in your preferred environment, then run `make test` and
`make metrics`.
