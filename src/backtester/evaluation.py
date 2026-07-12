from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from pathlib import Path
from statistics import NormalDist
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from backtester.data import PointInTimeDataHandler
from backtester.engine import BacktestResult, EventDrivenBacktester
from backtester.execution import CommissionModel, ExecutionModel
from backtester.cointegration import PairParams, fit_engle_granger_pair, fit_lookahead_pair
from backtester.portfolio import PairsVolatilitySizer, Portfolio
from backtester.strategy import PairsMeanReversionStrategy


@dataclass(frozen=True)
class Metrics:
    sharpe: float
    sharpe_se: float
    sortino: float
    max_drawdown: float
    hit_rate: float
    turnover: float
    exposure: float
    net_pnl: float
    gross_pnl_before_costs: float
    commission: float
    spread_cost: float
    slippage_cost: float
    observations: int
    deflated_sharpe_probability: float | None


@dataclass(frozen=True)
class EvaluationResult:
    label: str
    pair: tuple[str, str]
    params: PairParams
    backtest: BacktestResult
    metrics: Metrics
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    pairs_tested: int


@dataclass(frozen=True)
class LookaheadAudit:
    honest_fit_end: pd.Timestamp
    lookahead_fit_end: pd.Timestamp
    test_start: pd.Timestamp
    full_sample_end: pd.Timestamp
    leaked_observations: int
    beta_delta: float
    spread_mean_delta: float
    spread_std_delta: float

    @property
    def is_leaking_future(self) -> bool:
        return self.lookahead_fit_end > self.honest_fit_end and self.leaked_observations > 0


def price_frames_from_closes(
    closes: pd.DataFrame,
    *,
    spread_bps: float = 4.0,
    volume: float = 1_000_000.0,
    volatility_window: int = 20,
) -> dict[str, pd.DataFrame]:
    """Convert close prices into execution bars with conservative defaults."""

    closes = closes.sort_index()
    frames: dict[str, pd.DataFrame] = {}
    for symbol in closes.columns:
        close = closes[symbol].dropna()
        returns = close.pct_change()
        volatility = returns.rolling(volatility_window).std().bfill().fillna(0.01)
        frames[symbol] = pd.DataFrame(
            {
                "open": close,
                "high": close,
                "low": close,
                "close": close,
                "volume": volume,
                "spread_bps": spread_bps,
                "volatility": volatility,
            }
        )
    return frames


def train_test_dates(prices: pd.DataFrame, train_fraction: float = 0.6) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    index = prices.dropna().sort_index().index
    if len(index) < 80:
        raise ValueError("at least 80 rows are required for train/test evaluation")
    split = int(len(index) * train_fraction)
    split = min(max(split, 30), len(index) - 30)
    return pd.Timestamp(index[0]), pd.Timestamp(index[split - 1]), pd.Timestamp(index[split]), pd.Timestamp(index[-1])


def run_pair_oos_backtest(
    prices: pd.DataFrame,
    pair: tuple[str, str],
    *,
    train_fraction: float = 0.6,
    lookahead: bool = False,
    pairs_tested: int = 1,
    initial_cash: float = 1_000_000.0,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
) -> EvaluationResult:
    prices = prices.loc[:, list(pair)].dropna().sort_index()
    train_start, train_end, test_start, test_end = train_test_dates(prices, train_fraction=train_fraction)

    if lookahead:
        params = fit_lookahead_pair(prices, pair[0], pair[1])
        label = "lookahead"
    else:
        params = fit_engle_granger_pair(prices, pair[0], pair[1], start=train_start, end=train_end)
        label = "honest_oos"

    test_prices = prices.loc[prices.index >= test_start]
    data_handler = PointInTimeDataHandler(price_frames_from_closes(test_prices))
    strategy = PairsMeanReversionStrategy(data_handler, params, entry_z=entry_z, exit_z=exit_z)
    portfolio = Portfolio(
        initial_cash=initial_cash,
        sizer=PairsVolatilitySizer(risk_budget=0.02, max_gross_exposure=1.0),
    )
    execution = ExecutionModel(
        commission_model=CommissionModel(bps=0.5, per_share=0.0, minimum=0.0),
        fixed_spread_bps=4.0,
        impact_coefficient=0.10,
        reference_notional=1_000_000.0,
        participation_cap=0.10,
    )
    backtest = EventDrivenBacktester(data_handler, strategy, portfolio, execution).run()
    metrics = compute_metrics(backtest, initial_cash=initial_cash, pairs_tested=pairs_tested)
    return EvaluationResult(
        label=label,
        pair=pair,
        params=params,
        backtest=backtest,
        metrics=metrics,
        train_start=train_start,
        train_end=train_end,
        test_start=test_start,
        test_end=test_end,
        pairs_tested=pairs_tested,
    )


def audit_lookahead_fit(
    correct: EvaluationResult,
    lookahead: EvaluationResult,
    prices: pd.DataFrame,
) -> LookaheadAudit:
    """Verify the broken demo actually used observations unavailable in train.

    This is intentionally an audit of the bad implementation, not a safety
    check. The honest result must end its fit at the training boundary; the
    broken result should end at the full sample boundary and therefore include
    rows from the OOS period.
    """

    pair_prices = prices.loc[:, list(correct.pair)].dropna().sort_index()
    leaked = pair_prices.loc[pair_prices.index > correct.train_end]
    return LookaheadAudit(
        honest_fit_end=correct.params.fit_end,
        lookahead_fit_end=lookahead.params.fit_end,
        test_start=correct.test_start,
        full_sample_end=pd.Timestamp(pair_prices.index[-1]),
        leaked_observations=len(leaked),
        beta_delta=float(lookahead.params.beta - correct.params.beta),
        spread_mean_delta=float(lookahead.params.spread_mean - correct.params.spread_mean),
        spread_std_delta=float(lookahead.params.spread_std - correct.params.spread_std),
    )


def compute_metrics(
    backtest: BacktestResult,
    *,
    initial_cash: float,
    pairs_tested: int = 1,
    periods_per_year: int = 252,
) -> Metrics:
    equity_curve = backtest.equity_curve
    if equity_curve.empty or len(equity_curve) < 2:
        return Metrics(
            sharpe=0.0,
            sharpe_se=0.0,
            sortino=0.0,
            max_drawdown=0.0,
            hit_rate=0.0,
            turnover=0.0,
            exposure=0.0,
            net_pnl=0.0,
            gross_pnl_before_costs=0.0,
            commission=0.0,
            spread_cost=0.0,
            slippage_cost=0.0,
            observations=0,
            deflated_sharpe_probability=None,
        )

    equity = equity_curve["equity"].astype(float)
    returns = equity.pct_change().dropna()
    returns = returns.replace([np.inf, -np.inf], np.nan).dropna()

    sharpe = annualized_sharpe(returns, periods_per_year)
    sharpe_se = sharpe_standard_error(returns, periods_per_year)
    sortino = annualized_sortino(returns, periods_per_year)
    drawdown = equity / equity.cummax() - 1.0
    max_drawdown = float(drawdown.min())
    active_returns = returns[returns != 0]
    hit_rate = float((active_returns > 0).mean()) if len(active_returns) else 0.0

    mean_equity = float(equity.mean())
    traded_notional = sum(fill.notional for fill in backtest.fills)
    turnover = 0.0 if mean_equity == 0 else float(traded_notional / mean_equity)
    exposure = float(equity_curve["exposure"].astype(float).mean()) if "exposure" in equity_curve else 0.0

    commission = sum(fill.commission for fill in backtest.fills)
    spread_cost = sum(fill.spread_cost for fill in backtest.fills)
    slippage_cost = sum(fill.slippage_cost for fill in backtest.fills)
    net_pnl = float(equity.iloc[-1] - initial_cash)
    gross_pnl_before_costs = float(net_pnl + commission + spread_cost + slippage_cost)
    dsr = deflated_sharpe_probability(returns, pairs_tested) if pairs_tested > 1 else None

    return Metrics(
        sharpe=sharpe,
        sharpe_se=sharpe_se,
        sortino=sortino,
        max_drawdown=max_drawdown,
        hit_rate=hit_rate,
        turnover=turnover,
        exposure=exposure,
        net_pnl=net_pnl,
        gross_pnl_before_costs=gross_pnl_before_costs,
        commission=float(commission),
        spread_cost=float(spread_cost),
        slippage_cost=float(slippage_cost),
        observations=len(returns),
        deflated_sharpe_probability=dsr,
    )


def annualized_sharpe(returns: pd.Series, periods_per_year: int = 252) -> float:
    std = float(returns.std(ddof=1))
    if len(returns) < 2 or std == 0:
        return 0.0
    return float(sqrt(periods_per_year) * returns.mean() / std)


def sharpe_standard_error(returns: pd.Series, periods_per_year: int = 252) -> float:
    std = float(returns.std(ddof=1))
    if len(returns) < 2 or std == 0:
        return 0.0
    period_sharpe = float(returns.mean() / std)
    return float(sqrt(periods_per_year) * sqrt((1.0 + 0.5 * period_sharpe**2) / len(returns)))


def annualized_sortino(returns: pd.Series, periods_per_year: int = 252) -> float:
    downside = returns[returns < 0]
    downside_std = float(downside.std(ddof=1))
    if len(downside) < 2 or downside_std == 0:
        return 0.0
    return float(sqrt(periods_per_year) * returns.mean() / downside_std)


def deflated_sharpe_probability(returns: pd.Series, trials: int) -> float:
    clean = returns.replace([np.inf, -np.inf], np.nan).dropna()
    std = float(clean.std(ddof=1))
    if trials <= 1 or len(clean) < 3 or std == 0:
        return float("nan")
    sr = float(clean.mean() / std)
    skew = float(clean.skew()) if len(clean) > 2 else 0.0
    kurtosis = float(clean.kurt()) + 3.0 if len(clean) > 3 else 3.0
    variance = max((1.0 - skew * sr + ((kurtosis - 1.0) / 4.0) * sr**2) / (len(clean) - 1), 1e-12)
    sigma_sr = sqrt(variance)

    normal = NormalDist()
    euler_gamma = 0.5772156649015329
    z1 = normal.inv_cdf(1.0 - 1.0 / trials)
    z2 = normal.inv_cdf(1.0 - 1.0 / (trials * np.e))
    expected_max_null_sr = sigma_sr * ((1.0 - euler_gamma) * z1 + euler_gamma * z2)
    return float(normal.cdf((sr - expected_max_null_sr) / sigma_sr))


def plot_equity_comparison(correct: EvaluationResult, lookahead: EvaluationResult, path: Path) -> None:
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    for result, label in ((correct, "Honest OOS"), (lookahead, "Broken lookahead")):
        equity = result.backtest.equity_curve["equity"].astype(float)
        normalized = equity / equity.iloc[0]
        ax.plot(normalized.index, normalized.to_numpy(), label=f"{label} Sharpe={result.metrics.sharpe:.2f}")
    ax.set_title("Correct OOS vs Lookahead-Inflated Pair Backtest")
    ax.set_ylabel("Equity growth")
    ax.set_xlabel("Date")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def resume_metrics_block(
    correct: EvaluationResult,
    lookahead: EvaluationResult,
    *,
    instruments: Iterable[str],
    data_start: pd.Timestamp,
    data_end: pd.Timestamp,
    positive_pair_count: int | None = None,
    cointegrated_pair_count: int | None = None,
    pair_count: int | None = None,
    max_lookahead_inflation: tuple[str, float] | None = None,
) -> str:
    years = (pd.Timestamp(data_end) - pd.Timestamp(data_start)).days / 365.25
    dsr = correct.metrics.deflated_sharpe_probability
    dsr_text = "n/a" if dsr is None or np.isnan(dsr) else f"{dsr:.3f}"
    distinguishable = (
        "yes"
        if correct.metrics.sharpe_se > 0 and abs(correct.metrics.sharpe / correct.metrics.sharpe_se) > 1.96
        else "no"
    )
    return "\n".join(
        [
            "RESUME_METRICS",
            f"Data span: {pd.Timestamp(data_start).date()} to {pd.Timestamp(data_end).date()} ({years:.1f} years)",
            f"Instruments: {len(set(instruments))}; pairs tested: {correct.pairs_tested}",
            (
                f"Pairs passing train Engle-Granger p<0.05: {cointegrated_pair_count}/{pair_count}"
                if cointegrated_pair_count is not None and pair_count is not None
                else "Pairs passing train Engle-Granger p<0.05: n/a"
            ),
            f"Selected pair: {correct.pair[0]}/{correct.pair[1]} (train Engle-Granger p={correct.params.coint_pvalue:.4f})",
            f"Train window: {correct.train_start.date()} to {correct.train_end.date()}",
            f"Out-of-sample window: {correct.test_start.date()} to {correct.test_end.date()}",
            f"Out-of-sample Sharpe: {correct.metrics.sharpe:.3f} (SE {correct.metrics.sharpe_se:.3f}; distinguishable from zero: {distinguishable})",
            f"Sortino: {correct.metrics.sortino:.3f}",
            f"Max drawdown: {correct.metrics.max_drawdown:.2%}",
            f"Hit rate: {correct.metrics.hit_rate:.2%}",
            f"Turnover: {correct.metrics.turnover:.2f}x",
            f"Average exposure: {correct.metrics.exposure:.2%}",
            f"PnL attribution: gross before costs {correct.metrics.gross_pnl_before_costs:,.2f}; commissions {correct.metrics.commission:,.2f}; spread {correct.metrics.spread_cost:,.2f}; slippage {correct.metrics.slippage_cost:,.2f}; net {correct.metrics.net_pnl:,.2f}",
            f"Deflated Sharpe probability after {correct.pairs_tested} trials: {dsr_text}",
            f"Positive OOS Sharpe pairs: {positive_pair_count if positive_pair_count is not None else 'n/a'}",
            f"Lookahead-inflated Sharpe: {lookahead.metrics.sharpe:.3f} vs honest {correct.metrics.sharpe:.3f}",
            (
                f"Max lookahead Sharpe inflation: {max_lookahead_inflation[1]:+.3f} ({max_lookahead_inflation[0]})"
                if max_lookahead_inflation is not None
                else "Max lookahead Sharpe inflation: n/a"
            ),
            "END_RESUME_METRICS",
        ]
    )


def lookahead_audit_block(audit: LookaheadAudit) -> str:
    status = "yes" if audit.is_leaking_future else "no"
    return "\n".join(
        [
            "Lookahead audit:",
            f"- Broken demo leaks future rows: {status}",
            f"- Honest fit ends: {audit.honest_fit_end.date()}",
            f"- Broken fit ends: {audit.lookahead_fit_end.date()}",
            f"- OOS starts: {audit.test_start.date()}",
            f"- Full sample ends: {audit.full_sample_end.date()}",
            f"- Future observations included in broken fit: {audit.leaked_observations}",
            f"- Beta delta, broken minus honest: {audit.beta_delta:.6f}",
            f"- Spread mean delta, broken minus honest: {audit.spread_mean_delta:.6f}",
            f"- Spread std delta, broken minus honest: {audit.spread_std_delta:.6f}",
        ]
    )


def all_pairs_metrics_table(results: Sequence[tuple[EvaluationResult, EvaluationResult]]) -> str:
    lines = [
        "All-pair OOS results:",
        "",
        "| Pair | Train coint p | Honest OOS Sharpe | Lookahead Sharpe | Sharpe delta | Net PnL | Max DD | Trades |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    sorted_results = sorted(results, key=lambda item: item[0].metrics.sharpe, reverse=True)
    for correct, lookahead in sorted_results:
        pair = f"{correct.pair[0]}/{correct.pair[1]}"
        trade_count = len(correct.backtest.fills)
        lines.append(
            "| "
            f"{pair} | "
            f"{correct.params.coint_pvalue:.4f} | "
            f"{correct.metrics.sharpe:.3f} | "
            f"{lookahead.metrics.sharpe:.3f} | "
            f"{lookahead.metrics.sharpe - correct.metrics.sharpe:.3f} | "
            f"{correct.metrics.net_pnl:,.2f} | "
            f"{correct.metrics.max_drawdown:.2%} | "
            f"{trade_count} |"
        )
    return "\n".join(lines)


def positive_pairs_summary(results: Sequence[tuple[EvaluationResult, EvaluationResult]]) -> str:
    positives = [correct for correct, _lookahead in results if correct.metrics.sharpe > 0]
    if not positives:
        return "Positive OOS Sharpe pairs: none."
    names = ", ".join(f"{result.pair[0]}/{result.pair[1]} ({result.metrics.sharpe:.3f})" for result in positives)
    return f"Positive OOS Sharpe pairs: {names}."


def max_lookahead_inflation(results: Sequence[tuple[EvaluationResult, EvaluationResult]]) -> tuple[str, float]:
    best_pair = "n/a"
    best_delta = float("-inf")
    for correct, lookahead in results:
        delta = lookahead.metrics.sharpe - correct.metrics.sharpe
        if delta > best_delta:
            best_delta = delta
            best_pair = f"{correct.pair[0]}/{correct.pair[1]}"
    return best_pair, float(best_delta)
