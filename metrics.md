RESUME_METRICS
Data span: 2014-01-02 to 2026-07-10 (12.5 years)
Instruments: 16; pairs tested: 8
Pairs passing train Engle-Granger p<0.05: 2/8
Selected pair: KO/PEP (train Engle-Granger p=0.0039)
Train window: 2014-01-02 to 2021-07-01
Out-of-sample window: 2021-07-02 to 2026-07-10
Out-of-sample Sharpe: -0.578 (SE 0.448; distinguishable from zero: no)
Sortino: -0.538
Max drawdown: -3.29%
Hit rate: 47.84%
Turnover: 0.63x
Average exposure: 5.68%
PnL attribution: gross before costs -21,506.93; commissions 31.58; spread 126.34; slippage 180.22; net -21,845.07
Deflated Sharpe probability after 8 trials: 0.003
Positive OOS Sharpe pairs: 2
Lookahead-inflated Sharpe: -0.353 vs honest -0.578
Max lookahead Sharpe inflation: +1.542 (GS/MS)
END_RESUME_METRICS

Lookahead audit:
- Broken demo leaks future rows: yes
- Honest fit ends: 2021-07-01
- Broken fit ends: 2026-07-10
- OOS starts: 2021-07-02
- Full sample ends: 2026-07-10
- Future observations included in broken fit: 1260
- Beta delta, broken minus honest: -0.290271
- Spread mean delta, broken minus honest: -0.000000
- Spread std delta, broken minus honest: 0.058405

Positive OOS Sharpe pairs: HD/LOW (0.069), GLD/SLV (0.016).

All-pair OOS results:

| Pair | Train coint p | Honest OOS Sharpe | Lookahead Sharpe | Sharpe delta | Net PnL | Max DD | Trades |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HD/LOW | 0.4950 | 0.069 | 0.000 | -0.069 | 2,844.07 | -1.74% | 2 |
| GLD/SLV | 0.3043 | 0.016 | 0.373 | 0.357 | 660.33 | -4.09% | 2 |
| MA/V | 0.0633 | -0.125 | -0.345 | -0.221 | -1,172.95 | -0.57% | 2 |
| JPM/BAC | 0.2056 | -0.225 | 0.855 | 1.080 | -21,065.05 | -4.56% | 6 |
| XOM/CVX | 0.5392 | -0.225 | 1.063 | 1.288 | -18,025.60 | -2.83% | 2 |
| GS/MS | 0.2564 | -0.536 | 1.005 | 1.542 | -33,420.60 | -4.18% | 2 |
| KO/PEP | 0.0039 | -0.578 | -0.353 | 0.225 | -21,845.07 | -3.29% | 10 |
| EWA/EWC | 0.0164 | -0.743 | 0.289 | 1.032 | -32,242.30 | -3.79% | 2 |

Comparison plot: artifacts/correct_vs_lookahead.png
All-pair CSV: artifacts/all_pairs_metrics.csv

Candidate pairs tested:
- KO/PEP
- XOM/CVX
- MA/V
- HD/LOW
- JPM/BAC
- GS/MS
- EWA/EWC
- GLD/SLV

Interpretation:
The framework did not find a robust after-cost pair-trading edge in this fixed basket. Positive individual OOS Sharpe values, if any, should be treated as diagnostics until they survive the multiple-testing and stability checks.
