# MA / V pairs-trading research

The canonical workflow is `pairs-trader.ipynb`. It compares a fixed V-on-MA log-price regression trained before 2023 with a rolling walk-forward model, evaluated from 2023 through November 1, 2026. `ref.py` is the original oil-futures example only; it is not part of this pipeline.

## Run

From the repository root:

```sh
python3 -m pip install -r project/requirements.txt
python3 -m unittest discover -s project
python3 project/run_analysis.py
```

The runner loads `data/ma_v_adjusted_close.csv`; only a missing cache triggers a Yahoo download. `--refresh` intentionally replaces the snapshot, so adjusted historical prices and results can change. The exclusive download end is November 20, 2026. The adjacent JSON records provenance and a SHA-256 hash. Exact package versions used for generated results are recorded in `results/environment.json`.

## Implementation

- `strategy.py`: V ~ constant + MA; aligned cointegration direction, past-only residual normalization, fixed/rolling signals and window diagnostics.
- `backtesting.py`: one sequential position engine, share/cash accounting, hedge-weighted or equal-dollar entry sizing, costs and complete trade ledger.
- `run_analysis.py`: identical-period comparisons, predefined sensitivity checks, CSV exports and charts.
- `test_strategy.py`: offline checks of timing, P&L, transaction costs, forced liquidation, stop cooldown, eligibility exits, flat periods and future-data independence.

Baseline settings: 100-day lookback, 20-day refits, p < 0.05, entry |z| > 1.5, exit at the directional 0.5 boundary, stop |z| >= 4, and maximum 60 trading intervals. A stop blocks re-entry until an eligible signal returns inside the entry threshold. A close signal executes at the next close. Test evaluation starts flat and ends liquidated. Entry hedge weights sum to one in absolute value; shares stay fixed until exit, while later model fits may change exit signals. Transaction costs are 5 bps per traded dollar on each entry/exit. Financing, borrow fees, taxes and cash interest are excluded. Sensitivities are descriptive, not a test-set optimization procedure.

## Outputs and interpretation

Start with [results/analysis_summary.md](results/analysis_summary.md), [results/comparison.csv](results/comparison.csv) and [results/rolling_hedge_trades.csv](results/rolling_hedge_trades.csv). Daily ledgers, all fitted windows, signal tables, entry/cost sensitivity, window sensitivity, portfolio charts and individual trade charts are saved alongside them.

The revised implementation differs from the earlier team backtest in execution timing, weights and risk rules. Its return must not be presented as a controlled before/after bug-fix improvement. Test data has already been inspected during development; results are exploratory and require independent future confirmation. Few trades and failed cointegration gates are findings to report.

The proposal template still needs team details, contributions, course-specific requirements and relevant citations. Generated analysis is a starting point for the final report, not a completed course submission.
