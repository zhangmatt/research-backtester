RESUME_METRICS
Data span: 2014-01-02 to 2026-07-09 (12.5 years)
Instruments: 16; pairs tested: 8
Selected pair: KO/PEP (train Engle-Granger p=0.0039)
Train window: 2014-01-02 to 2021-07-01
Out-of-sample window: 2021-07-02 to 2026-07-09
Out-of-sample Sharpe: -0.559 (SE 0.448; distinguishable from zero: no)
Sortino: -0.515
Max drawdown: -3.23%
Hit rate: 47.93%
Turnover: 0.63x
Average exposure: 5.67%
PnL attribution: gross before costs -20,858.49; commissions 31.58; spread 126.34; slippage 180.22; net -21,196.63
Deflated Sharpe probability after 8 trials: 0.003
Positive OOS Sharpe pairs: 2
Lookahead-inflated Sharpe: -0.341 vs honest -0.559
END_RESUME_METRICS

Lookahead audit:
- Broken demo leaks future rows: yes
- Honest fit ends: 2021-07-01
- Broken fit ends: 2026-07-09
- OOS starts: 2021-07-02
- Full sample ends: 2026-07-09
- Future observations included in broken fit: 1259
- Beta delta, broken minus honest: -0.289877
- Spread mean delta, broken minus honest: 0.000000
- Spread std delta, broken minus honest: 0.058431

Positive OOS Sharpe pairs: HD/LOW (0.029), GLD/SLV (0.016).

All-pair OOS results:

| Pair | Train coint p | Honest OOS Sharpe | Lookahead Sharpe | Sharpe delta | Net PnL | Max DD | Trades |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HD/LOW | 0.4950 | 0.029 | 0.000 | -0.029 | 1,068.57 | -1.74% | 2 |
| GLD/SLV | 0.3043 | 0.016 | 0.374 | 0.358 | 606.28 | -4.09% | 2 |
| MA/V | 0.0633 | -0.163 | -0.390 | -0.228 | -1,521.98 | -0.57% | 2 |
| XOM/CVX | 0.5392 | -0.213 | 1.063 | 1.276 | -17,041.36 | -2.83% | 2 |
| JPM/BAC | 0.2056 | -0.243 | 0.855 | 1.098 | -22,605.84 | -4.56% | 6 |
| GS/MS | 0.2564 | -0.530 | 1.006 | 1.535 | -32,888.80 | -4.10% | 2 |
| KO/PEP | 0.0039 | -0.559 | -0.341 | 0.218 | -21,196.63 | -3.23% | 10 |
| EWA/EWC | 0.0164 | -0.748 | 0.270 | 1.018 | -32,462.47 | -3.79% | 2 |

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
