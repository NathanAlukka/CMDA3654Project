# Mastercard–Visa Pairs Trading — CMDA 3654

**Team:** Brendan Alva, Nathan Alukka, and Noah Khan

**Course:** CMDA 3654, Virginia Tech — Fall 2026

This project investigates whether deviations in the historical relationship between Mastercard (MA) and Visa (V) can support a systematic pairs-trading strategy. Python code estimates the relationship between log prices, tests cointegration, converts the spread into a z-score, and evaluates opposing stock positions with explicit execution timing, costs, and risk rules.

## Version and reproducibility notice

The code included here is the implementation currently available on the repository's `main` branch. It compares fixed and rolling models using saved 2020–2026 prices, a 2023 test start, a stop threshold of 4, and a maximum holding period of 60 trading intervals.

The team's subsequent final-strategy specification is different: a **fixed model**, spread `log(V) - beta * log(MA)`, fit before January 1, 2021 using observations from 2016 onward, test January 1, 2021–November 30, 2026, stop threshold **3.5**, and **no fixed holding-day limit**. That revised source and its matching data/results were not available on the fetched remote branches when this package was prepared. The earlier +0.37% presentation result also predates the stop-loss revision. Do not treat this archive as reproducing that figure or the revised final strategy. The final revision needs to be incorporated before submitting code that matches the latest website settings.

The instructions below describe the actual executable code included in this package.

## Quick start

Tested with **Python 3.12.10**. Run the following commands from the folder containing this README after extracting the ZIP:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r project/requirements-lock.txt
python -m unittest discover -s project -v
python project/run_analysis.py
```

On Windows, use `py -3.12 -m venv .venv` and `.venv\Scripts\activate` instead of the first two commands. Then use the same `python` commands.

`requirements-lock.txt` pins the direct packages used in the verified environment. `requirements.txt` lists unpinned direct dependencies for convenience. Installation needs internet access; analysis uses the bundled CSV and does not require a Yahoo Finance download, account, or API key. Outputs are written relative to the script's location, so changing the working directory does not relocate results. The commands above assume the repository root.

The test command should report **7 passing checks**. The analysis prints a comparison table and writes CSV/PNG results under `project/results/`. It replaces files in that directory; copy the supplied outputs elsewhere first if you want to preserve them unchanged. Execution time depends on the machine.

### Notebook (optional)

The same workflow is available in `project/pairs-trader.ipynb`. Open it in VS Code or Jupyter with the virtual environment selected as the Python kernel, then restart the kernel and run all cells in order. For JupyterLab:

```sh
python -m pip install jupyterlab
python -m jupyterlab project/pairs-trader.ipynb
```

The command-line runner is sufficient to reproduce the exported results; JupyterLab is optional.

## Repository structure

```text
README.md                         Project overview and run instructions
project/
  strategy.py                     Past-only fixed/rolling signal estimation
  backtesting.py                  Sequential shares/cash ledger and trade log
  run_analysis.py                 Data loading, experiments, plots, CSV exports
  test_strategy.py                Offline behavioral and accounting checks
  pairs-trader.ipynb              Executed explanatory notebook
  requirements.txt               Direct dependencies, unpinned
  requirements-lock.txt          Direct dependencies, pinned to tested versions
  data/                          Saved adjusted closes and source metadata
  results/                       Saved tables, diagnostics, charts, versions
  ref.py                         Original oil-futures reference; not the entry point
docs/                            GitHub Pages website and supporting materials
```

The original `ref.py` uses Databento oil-futures data and requires separate credentials/dependencies. It is retained as a reference only; it is not imported or executed by the MA/V analysis. Do not run every Python file as a single workflow. Proposal templates and editor/operating-system files are excluded from the submission ZIP.

## Included methodology

1. Load adjusted daily MA/V closes; validate positive, finite prices and sorted, unique dates.
2. Transform prices to natural logarithms.
3. Fit `log(V) = alpha + beta * log(MA) + residual` and test cointegration in the same direction.
4. Standardize residuals using historical training-window statistics only. A window is eligible when the cointegration p-value is below 0.05 and the spread variation is valid.
5. Compare a fixed fit on pre-2023 observations with rolling fits using the preceding 100 observations, updated every 20 observations.
6. Generate signals sequentially, apply the previous day's signal at the next close, and hold shares until exit.
7. Record cash, holdings, costs, exits, portfolio equity, drawdown, and individual trade returns.
8. Compare equal-dollar and hedge-ratio entry sizing, then run predefined entry/cost and window sensitivities.

The included spread subtracts the fitted intercept. The later specification uses `log(V) - beta * log(MA)` without that subtraction. Subtracting a fixed intercept shifts the spread level, but centering with the corresponding training mean cancels that constant in the z-score.

### Included configuration

| Setting | Value in executable source |
|---|---|
| Cached prices | January 2, 2020–November 19, 2026; 1,731 aligned observations |
| Download request | January 1, 2020–November 20, 2026; end is exclusive |
| Evaluation interval | January 1, 2023–November 1, 2026; available trading dates only |
| Initial capital | $100,000 |
| Entry / directional exit | 1.5 / 0.5 |
| Stop / maximum holding | 4 / 60 trading intervals |
| Baseline costs | 5 basis points (0.05%) per traded dollar on entry and exit |
| Hedge sizing | Absolute entry weights sum to one; shares fixed until exit |
| Execution | Close-t signal executes at close t+1; exposure earns subsequent returns |
| Test boundaries | Start flat; liquidate at the final test close |

After a stop, re-entry is blocked until an eligible signal returns inside the entry threshold. Loss of eligibility also closes a position. Borrow fees, financing, taxes, cash interest, and intraday execution are excluded.

## Results reproduced by this code

| Model | Sizing | Final equity | Net return | Trades |
|---|---|---:|---:|---:|
| Fixed | Hedge ratio | $100,000.00 | 0.00% | 0 |
| Fixed | Equal dollar | $100,000.00 | 0.00% | 0 |
| Rolling | Hedge ratio | $99,537.79 | −0.46% | 1 |
| Rolling | Equal dollar | $99,426.02 | −0.57% | 1 |

The fixed fit fails its training cointegration gate (p approximately 0.1487), so it stays in cash. The rolling baseline has one stopped trade. Small floating-point differences may occur across package versions and platforms. A no-trade strategy has undefined Sharpe ratio and win rate.

Principal outputs:

- `project/results/comparison.csv`: model/sizing performance table.
- `project/results/*_windows.csv`: estimation dates, regression parameters, cointegration results.
- `project/results/*_signals.csv`: log prices and fitted trading signals.
- `project/results/*_daily.csv`: daily shares/cash-derived accounting and returns.
- `project/results/*_trades.csv`: entry/exit dates, reasons, costs, and net trade P&L.
- `project/results/sensitivity.csv`: predefined entry/cost comparisons.
- `project/results/window_sensitivity.csv`: 60/100/250-observation comparisons.
- `project/results/*.png`: portfolio/drawdown, signal diagnostics, and trade charts.
- `project/results/environment.json`: core package versions used to generate results.

These exploratory experiments do not establish future profitability. The test period was inspected during development, sensitivity settings change results substantially, and few trades limit statistical conclusions.

## Data provenance and refreshing

`project/data/ma_v_adjusted_close.json` records the requested date range, source, download timestamp, missing-value counts, and the CSV's SHA-256 checksum. The submitted CSV is the reproducible input. To intentionally replace it using Yahoo Finance:

```sh
python project/run_analysis.py --refresh
```

Refreshing requires internet access and can change historical adjusted prices and results. It overwrites the cache and provenance metadata. Omit `--refresh` when reproducing the supplied output. If a CSV is absent, the runner attempts a download automatically.

## Website and final materials

- Website: https://nathanalukka.github.io/CMDA3654Project/
- Repository: https://github.com/NathanAlukka/CMDA3654Project
- Shared paper: https://docs.google.com/document/d/12Mr99B2Dl_9N-_PC4yivOKzQ2pSZvH112vJNxh2Hjfo/edit?usp=sharing
- Shared slides: https://virginiatech-my.sharepoint.com/:p:/g/personal/brendanalva_vt_edu/IQBJjx0hbkxFSa0Iv294r_zYATRCoyuiAxQQCSXbKbT5VCw?e=kXikzo

`docs/` is a static site: it does not require Python, a database, or a build step. For local viewing, run `python -m http.server 8000 --directory docs` and open `http://localhost:8000`. The bundled PDF/PowerPoint are earlier document snapshots; the shared links may contain newer edits.
