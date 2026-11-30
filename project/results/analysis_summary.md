# Analysis results

Evaluation: 2023-01-01 through 2026-11-01 (available trading dates only).

| Model | Weights | Final equity | Net return | Trades | Sharpe |
|---|---|---:|---:|---:|---:|
| fixed | hedge | $100,000.00 | 0.00% | 0 | undefined |
| fixed | equal | $100,000.00 | 0.00% | 0 | undefined |
| rolling | hedge | $99,537.79 | -0.46% | 1 | -0.57 |
| rolling | equal | $99,426.02 | -0.57% | 1 | -0.56 |

Fixed training-window cointegration p-value: 0.1487. An ineligible fixed fit remains in cash; no-trade Sharpe and win rate are undefined.

## Baseline rolling trades

- 2025-08-01 to 2025-08-04: stop, 1 trading intervals, entry z=-3.71, exit z=-4.72, net P&L $-462.21, costs $100.63.

## Regression-window sensitivity

- 60 historical days: 4.20% net return, 12 trades.
- 100 historical days: -0.46% net return, 1 trades.
- 250 historical days: -0.13% net return, 1 trades.

Performance changes materially with the estimation window. The favorable 60-day case is exploratory and does not replace the 100-day baseline.

## Interpretation and limits

The baseline is specified before this revised run: entry 1.5, exit 0.5, stop 4, maximum holding 60 trading intervals, 5 bps per traded dollar, hedge-ratio sizing. Cash earns zero and borrowing/financing/taxes are excluded. Signals execute at the next close; shares remain fixed until exit and the final close liquidates remaining exposure.

The earlier approximately -3% result used different position, sizing, execution and risk assumptions. This run is a revised strategy, not an isolated estimate of a bug fix.

Entry/cost and regression-window sensitivity tables are descriptive checks, not independent confirmation. Favorable cells must not replace the baseline after seeing the test results. The small number of trades prevents a reliable general profitability claim.

The test period was already inspected during development. Rolling fits use past observations, but model choices still reflect a previously viewed evaluation period. Independent confirmation needs later untouched observations.

## Remaining team deliverables

Add team names, actual contributions, course-specific requirements, relevant literature citations, and presentation material. The existing proposal template is still unfilled. No future out-of-sample performance can be established from this historical run.
