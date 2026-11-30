"""Close-to-close share ledger. A close signal executes at the NEXT close."""
import numpy as np
import pandas as pd


def run_backtest(df, entry_threshold=1.5, exit_threshold=.5,
                 test_start='2023-01-01', test_end='2026-11-01',
                 initial_capital=100000, cost_bps=5, weighting='hedge',
                 stop=4., max_holding=60, plot=False):
    """Freeze shares and hedge ratio at entry; gross exposure = entry equity.

    Costs apply to traded dollar notional on both entry and exit. Idle cash
    earns zero; financing, borrow charges and taxes are excluded. Signals at
    close t execute at close t+1; shares first earn returns on t+1 to t+2.
    Test starts flat, ends with liquidation. Costs reduce cash immediately.
    The third return value is a complete closed-trade ledger.
    """
    if weighting not in {'hedge', 'equal'}:
        raise ValueError('weighting must be hedge or equal')
    if not 0 <= exit_threshold < entry_threshold < stop:
        raise ValueError('Require 0 <= exit < entry < stop')
    if cost_bps < 0 or initial_capital <= 0 or max_holding < 1:
        raise ValueError('Invalid costs, capital or holding limit')
    bt = df.loc[test_start:test_end].copy()
    if len(bt) < 2:
        raise ValueError('Need at least two test observations')
    prices = np.exp(bt[['MA', 'V']])
    cash = float(initial_capital)
    shares = np.zeros(2)
    direction = 0
    blocked = False
    trade = None
    trades, rows = [], []
    previous_equity = initial_capital
    for i, date in enumerate(bt.index):
        px = prices.iloc[i].to_numpy()
        equity_before = cash + shares @ px
        gross_pnl = equity_before - previous_equity
        cost = 0.
        reason = ''
        signal = bt.iloc[i-1] if i else None
        z = float(signal.zscore) if signal is not None else np.nan
        eligible = signal is not None and signal.cointegrated == 1 and np.isfinite(z)
        if blocked and eligible and abs(z) < entry_threshold:
            blocked = False
        if direction:
            if i == len(bt)-1:
                reason = 'test_end'
            elif not eligible:
                reason = 'ineligible'
            elif abs(z) >= stop:
                reason, blocked = 'stop', True
            elif i - trade['entry_index'] >= max_holding:
                reason = 'max_holding'
            elif (direction == 1 and z >= -exit_threshold) or (direction == -1 and z <= exit_threshold):
                reason = 'reversion'
            if reason:
                cost = np.abs(shares * px).sum() * cost_bps / 1e4
                cash += shares @ px - cost
                shares[:] = 0
                trade.update(exit_date=date, exit_signal_date=bt.index[i-1],
                             exit_zscore=z, exit_reason=reason,
                             holding_days=i-trade['entry_index'],
                             net_pnl=cash-trade['entry_equity'],
                             transaction_cost=trade['entry_cost']+cost)
                trade['net_return'] = trade['net_pnl']/trade['entry_equity']
                trades.append(trade)
                trade, direction = None, 0
        elif i < len(bt)-1 and eligible and not blocked and entry_threshold < abs(z) < stop:
            beta = float(signal.hedge_ratio)
            if np.isfinite(beta):
                direction = 1 if z < 0 else -1
                weights = np.array([-beta, 1.]) if weighting == 'hedge' else np.array([-1., 1.])
                weights = direction * weights / np.abs(weights).sum()
                shares = equity_before * weights / px
                cost = np.abs(shares*px).sum()*cost_bps/1e4
                cash -= shares @ px + cost
                trade = dict(entry_date=date, entry_signal_date=bt.index[i-1],
                             entry_index=i, entry_zscore=z, hedge_ratio=beta,
                             direction=direction, entry_equity=equity_before, entry_cost=cost)
        equity = cash + shares @ px
        rows.append(dict(portfolio_value=equity, gross_pnl=gross_pnl,
                         transaction_cost=cost, net_pnl=equity-previous_equity,
                         strategy_return=equity/previous_equity-1,
                         position_y=direction, shares_MA=shares[0], shares_V=shares[1],
                         gross_exposure=np.abs(shares*px).sum(), exit_reason=reason))
        previous_equity = equity
    ledger = pd.DataFrame(rows, index=bt.index)
    for col in ledger: bt[col] = ledger[col]
    bt['drawdown'] = bt.portfolio_value / bt.portfolio_value.cummax().clip(lower=initial_capital)-1
    columns = ['entry_date','entry_signal_date','entry_index','entry_zscore','hedge_ratio',
               'direction','entry_equity','entry_cost','exit_date','exit_signal_date',
               'exit_zscore','exit_reason','holding_days','net_pnl','transaction_cost','net_return']
    trade_log = pd.DataFrame(trades, columns=columns)
    r = bt.strategy_return
    std = r.std()
    metrics = {'Initial Portfolio': initial_capital, 'Final Portfolio': bt.portfolio_value.iloc[-1],
               'Total Return': bt.portfolio_value.iloc[-1]/initial_capital-1,
               'Number of Trades': len(trade_log),
               'Win Rate': (trade_log.net_return > 0).mean() if len(trade_log) else np.nan,
               'Average Trade Return': trade_log.net_return.mean(),
               'Annualized Volatility': std*np.sqrt(252),
               'Sharpe Ratio': r.mean()/std*np.sqrt(252) if std > 0 else np.nan,
               'Maximum Drawdown': bt.drawdown.min(),
               'Transaction Costs': bt.transaction_cost.sum()}
    summary = pd.DataFrame({'Metric': list(metrics), 'Value': list(metrics.values())})
    if plot:
        import matplotlib.pyplot as plt
        bt.portfolio_value.plot(title='Portfolio value'); plt.show()
        bt.drawdown.plot(title='Drawdown'); plt.show()
    return bt, summary, trade_log
