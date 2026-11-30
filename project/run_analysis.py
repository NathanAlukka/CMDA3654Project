"""Run from any directory: python3 project/run_analysis.py [--refresh]."""
from pathlib import Path
import argparse
import json
import hashlib
import numpy as np
import pandas as pd
import matplotlib
if __name__ == '__main__':
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
from strategy import make_signals
from backtesting import run_backtest

ROOT = Path(__file__).resolve().parent
START, END = '2020-01-01', '2026-11-20'  # Download end is exclusive.
TEST_START, TEST_END = '2023-01-01', '2026-11-01'


def load_prices(refresh=False):
    path = ROOT/'data/ma_v_adjusted_close.csv'
    if refresh or not path.exists():
        import yfinance as yf
        raw = yf.download(['MA', 'V'], start=START, end=END, auto_adjust=True)
        prices = raw['Close'][['MA', 'V']].copy()
        if prices.empty:
            raise RuntimeError('Download returned no data; no cache was overwritten.')
        missing = prices.isna().sum().to_dict()
        prices = prices.dropna()
        prices.index = pd.to_datetime(prices.index).tz_localize(None)
        validate_prices(prices)
        path.parent.mkdir(exist_ok=True)
        prices.to_csv(path)
        metadata = dict(source='yfinance adjusted Close', requested_start=START,
                        exclusive_end=END, downloaded_at_utc=pd.Timestamp.now(tz='UTC').isoformat(),
                        dropped_missing=missing, rows=len(prices),
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        path.with_suffix('.json').write_text(json.dumps(metadata, indent=2)+'\n')
    prices = pd.read_csv(path, index_col=0, parse_dates=True)
    validate_prices(prices)
    return prices


def validate_prices(prices):
    if not prices.index.is_monotonic_increasing or prices.index.has_duplicates:
        raise ValueError('Dates must be sorted and unique')
    if not np.isfinite(prices[['MA','V']].to_numpy()).all() or (prices[['MA','V']] <= 0).any().any():
        raise ValueError('Prices must be finite and positive')


def analyze(prices):
    results = ROOT/'results'
    results.mkdir(exist_ok=True)
    comparisons, sensitivities = [], []
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    signal_sets = {}
    for model in ['fixed', 'rolling']:
        signals, diagnostics = make_signals(prices, model=model, test_start=TEST_START)
        signal_sets[model] = signals
        diagnostics.to_csv(results/f'{model}_windows.csv', index=False)
        signals.to_csv(results/f'{model}_signals.csv')
        for weighting in ['hedge','equal']:
            bt, summary, trades = run_backtest(signals, test_start=TEST_START,
                                              test_end=TEST_END, weighting=weighting)
            label = f'{model}_{weighting}'
            bt.to_csv(results/f'{label}_daily.csv')
            trades.to_csv(results/f'{label}_trades.csv', index=False)
            comparisons.append({'model': model, 'weighting': weighting,
                                **summary.set_index('Metric').Value.to_dict()})
            if weighting == 'hedge':
                bt.portfolio_value.plot(ax=axes[0], label=model)
                bt.drawdown.plot(ax=axes[1], label=model)
        # Predeclared sensitivity checks; no selection of a winning configuration.
        for entry in [1.5, 2., 2.5]:
            for cost in [0, 2, 5, 10]:
                _, summary, _ = run_backtest(signals, test_start=TEST_START,
                    test_end=TEST_END, entry_threshold=entry, cost_bps=cost)
                sensitivities.append(dict(model=model, entry=entry, cost_bps=cost,
                    **summary.set_index('Metric').Value.to_dict()))
    axes[0].set_ylabel('Portfolio ($)'); axes[1].set_ylabel('Drawdown')
    for ax in axes: ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(results/'portfolio_comparison.png'); plt.close(fig)
    rolling = signal_sets['rolling'].loc[TEST_START:TEST_END]
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    rolling.zscore.plot(ax=axes[0], label='z-score')
    for value in [-4,-1.5,-.5,.5,1.5,4]: axes[0].axhline(value, alpha=.3, linestyle='--')
    rolling.coint_pvalue.plot(ax=axes[1], label='Historical-window p-value')
    axes[1].axhline(.05, color='red', linestyle='--')
    for ax in axes: ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(results/'rolling_diagnostics.png'); plt.close(fig)
    # Every trade gets a context chart with execution dates marked.
    for model in ['fixed','rolling']:
        trades = pd.read_csv(results/f'{model}_hedge_trades.csv')
        signals = signal_sets[model]
        for number, trade in trades.iterrows():
            entry, exit_ = pd.Timestamp(trade.entry_date), pd.Timestamp(trade.exit_date)
            context = signals.loc[entry-pd.Timedelta(days=20):exit_+pd.Timedelta(days=20)]
            fig, ax = plt.subplots(figsize=(10,4))
            context.zscore.plot(ax=ax)
            ax.axvline(entry, color='green', label='Entry execution')
            ax.axvline(exit_, color='red', label='Exit execution')
            ax.set_title(f'{model} trade {number+1}: {trade.exit_reason}')
            ax.legend(); fig.tight_layout()
            fig.savefig(results/f'{model}_trade_{number+1}.png'); plt.close(fig)
    window_checks = []
    for lookback in [60, 100, 250]:
        signals, _ = make_signals(prices, lookback=lookback, test_start=TEST_START)
        _, summary, _ = run_backtest(signals, test_start=TEST_START, test_end=TEST_END)
        window_checks.append(dict(lookback=lookback,
            **summary.set_index('Metric').Value.to_dict()))
    pd.DataFrame(window_checks).to_csv(results/'window_sensitivity.csv', index=False)
    comparison = pd.DataFrame(comparisons)
    comparison.to_csv(results/'comparison.csv', index=False)
    pd.DataFrame(sensitivities).to_csv(results/'sensitivity.csv', index=False)
    write_summary(comparison, results)
    from importlib.metadata import version
    versions = {name: version(name) for name in
                ['yfinance','pandas','numpy','matplotlib','statsmodels','scikit-learn']}
    (results/'environment.json').write_text(json.dumps(versions, indent=2)+'\n')
    print(comparison.to_string(index=False))
    return comparison


def write_summary(comparison, results):
    lines = ['# Analysis results', '',
        'Evaluation: 2023-01-01 through 2026-11-01 (available trading dates only).', '',
        '| Model | Weights | Final equity | Net return | Trades | Sharpe |',
        '|---|---|---:|---:|---:|---:|']
    for _, r in comparison.iterrows():
        sharpe = f"{r['Sharpe Ratio']:.2f}" if pd.notna(r['Sharpe Ratio']) else 'undefined'
        lines.append(f"| {r.model} | {r.weighting} | ${r['Final Portfolio']:,.2f} | "
                     f"{r['Total Return']:.2%} | {int(r['Number of Trades'])} | {sharpe} |")
    fixed = pd.read_csv(results/'fixed_windows.csv').iloc[0]
    lines += ['', f"Fixed training-window cointegration p-value: {fixed.coint_pvalue:.4f}. "
              'An ineligible fixed fit remains in cash; no-trade Sharpe and win rate are undefined.', '',
              '## Baseline rolling trades', '']
    trades = pd.read_csv(results/'rolling_hedge_trades.csv')
    if trades.empty:
        lines.append('No baseline trades.')
    for _, t in trades.iterrows():
        lines.append(f"- {t.entry_date} to {t.exit_date}: {t.exit_reason}, "
            f"{int(t.holding_days)} trading intervals, entry z={t.entry_zscore:.2f}, "
            f"exit z={t.exit_zscore:.2f}, net P&L ${t.net_pnl:,.2f}, costs ${t.transaction_cost:.2f}.")
    lines += ['', '## Regression-window sensitivity', '']
    for _, r in pd.read_csv(results/'window_sensitivity.csv').iterrows():
        lines.append(f"- {int(r.lookback)} historical days: {r['Total Return']:.2%} net return, "
                     f"{int(r['Number of Trades'])} trades.")
    lines += ['', 'Performance changes materially with the estimation window. The favorable '
              '60-day case is exploratory and does not replace the 100-day baseline.', '',
              '## Interpretation and limits', '',
        'The baseline is specified before this revised run: entry 1.5, exit 0.5, stop 4, '
        'maximum holding 60 trading intervals, 5 bps per traded dollar, hedge-ratio sizing. '
        'Cash earns zero and borrowing/financing/taxes are excluded. Signals execute at the '
        'next close; shares remain fixed until exit and the final close liquidates remaining exposure.', '',
        'The earlier approximately -3% result used different position, sizing, execution and risk '
        'assumptions. This run is a revised strategy, not an isolated estimate of a bug fix.', '',
        'Entry/cost and regression-window sensitivity tables are descriptive checks, not '
        'independent confirmation. Favorable cells must not replace the baseline after seeing '
        'the test results. The small number of trades prevents a reliable general profitability claim.', '',
        'The test period was already inspected during development. Rolling fits use past observations, '
        'but model choices still reflect a previously viewed evaluation period. Independent '
        'confirmation needs later untouched observations.', '',
        '## Remaining team deliverables', '',
        'Add team names, actual contributions, course-specific requirements, relevant literature '
        'citations, and presentation material. The existing proposal template is still unfilled. '
        'No future out-of-sample performance can be established from this historical run.']
    (results/'analysis_summary.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--refresh', action='store_true')
    args = parser.parse_args()
    analyze(load_prices(args.refresh))
