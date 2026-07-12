from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from backtester.data_sources import download_yfinance_closes
from backtester.evaluation import (
    all_pairs_metrics_table,
    audit_lookahead_fit,
    lookahead_audit_block,
    max_lookahead_inflation,
    plot_equity_comparison,
    positive_pairs_summary,
    resume_metrics_block,
    run_pair_oos_backtest,
)


DEFAULT_PAIRS = [
    ("KO", "PEP"),
    ("XOM", "CVX"),
    ("MA", "V"),
    ("HD", "LOW"),
    ("JPM", "BAC"),
    ("GS", "MS"),
    ("EWA", "EWC"),
    ("GLD", "SLV"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full OOS pair evaluation and write metrics.md.")
    parser.add_argument("--start", default="2014-01-01")
    parser.add_argument("--end", default="2026-07-11")
    parser.add_argument("--train-fraction", type=float, default=0.6)
    parser.add_argument("--metrics-path", default="metrics.md")
    parser.add_argument("--plot-path", default="artifacts/correct_vs_lookahead.png")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    os.environ.setdefault("MPLCONFIGDIR", str(Path("artifacts/.matplotlib").resolve()))
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

    instruments = sorted({symbol for pair in DEFAULT_PAIRS for symbol in pair})
    closes = download_yfinance_closes(instruments, start=args.start, end=args.end)
    closes = closes.dropna(axis=1, how="all")

    all_results = []
    for pair in DEFAULT_PAIRS:
        missing = [symbol for symbol in pair if symbol not in closes.columns]
        if missing:
            raise RuntimeError(f"missing downloaded columns for {pair}: {missing}")
        pair_prices = closes.loc[:, list(pair)].dropna()
        correct = run_pair_oos_backtest(
            pair_prices,
            pair,
            train_fraction=args.train_fraction,
            lookahead=False,
            pairs_tested=len(DEFAULT_PAIRS),
        )
        lookahead = run_pair_oos_backtest(
            pair_prices,
            pair,
            train_fraction=args.train_fraction,
            lookahead=True,
            pairs_tested=len(DEFAULT_PAIRS),
        )
        all_results.append((correct, lookahead))

    if len(all_results) != len(DEFAULT_PAIRS):
        raise RuntimeError(f"expected {len(DEFAULT_PAIRS)} pair results, got {len(all_results)}")

    correct, lookahead = sorted(
        all_results,
        key=lambda item: float("inf") if pd.isna(item[0].params.coint_pvalue) else item[0].params.coint_pvalue,
    )[0]
    pair_prices = closes.loc[:, list(correct.pair)].dropna()
    audit = audit_lookahead_fit(correct, lookahead, pair_prices)
    if not audit.is_leaking_future:
        raise RuntimeError("lookahead audit failed: broken demo did not include future OOS observations")

    plot_path = Path(args.plot_path)
    plot_equity_comparison(correct, lookahead, plot_path)

    all_pairs_path = Path("artifacts/all_pairs_metrics.csv")
    all_pairs_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "pair": f"{result.pair[0]}/{result.pair[1]}",
                "train_coint_pvalue": result.params.coint_pvalue,
                "honest_oos_sharpe": result.metrics.sharpe,
                "honest_oos_sharpe_se": result.metrics.sharpe_se,
                "lookahead_sharpe": broken.metrics.sharpe,
                "sharpe_delta": broken.metrics.sharpe - result.metrics.sharpe,
                "net_pnl": result.metrics.net_pnl,
                "max_drawdown": result.metrics.max_drawdown,
                "hit_rate": result.metrics.hit_rate,
                "turnover": result.metrics.turnover,
                "fills": len(result.backtest.fills),
            }
            for result, broken in all_results
        ]
    ).sort_values("honest_oos_sharpe", ascending=False).to_csv(all_pairs_path, index=False)

    block = resume_metrics_block(
        correct,
        lookahead,
        instruments=instruments,
        data_start=pd.Timestamp(pair_prices.index[0]),
        data_end=pd.Timestamp(pair_prices.index[-1]),
        positive_pair_count=sum(1 for result, _broken in all_results if result.metrics.sharpe > 0),
        cointegrated_pair_count=sum(1 for result, _broken in all_results if result.params.coint_pvalue < 0.05),
        pair_count=len(all_results),
        max_lookahead_inflation=max_lookahead_inflation(all_results),
    )
    metrics_text = "\n".join(
        [
            block,
            "",
            lookahead_audit_block(audit),
            "",
            positive_pairs_summary(all_results),
            "",
            all_pairs_metrics_table(all_results),
            "",
            f"Comparison plot: {plot_path.as_posix()}",
            f"All-pair CSV: {all_pairs_path.as_posix()}",
            "",
            "Candidate pairs tested:",
            *[f"- {x}/{y}" for x, y in DEFAULT_PAIRS],
            "",
            "Interpretation:",
            "The framework did not find a robust after-cost pair-trading edge in this fixed basket. Positive individual OOS Sharpe values, if any, should be treated as diagnostics until they survive the multiple-testing and stability checks.",
            "",
        ]
    )
    Path(args.metrics_path).write_text(metrics_text)
    print(block)
    print()
    print(positive_pairs_summary(all_results))
    print()
    print(all_pairs_metrics_table(all_results))
    print(f"\nWrote {args.metrics_path}")
    print(f"Wrote {plot_path}")
    print(f"Wrote {all_pairs_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
