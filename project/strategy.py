"""Past-only V ~ MA signals; fixed training baseline and rolling walk-forward fits."""
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint
from sklearn.linear_model import LinearRegression


def make_signals(prices, test_start='2023-01-01', lookback=100, step=20,
                 p_threshold=.05, model='rolling'):
    if model not in {'fixed', 'rolling'}:
        raise ValueError('model must be fixed or rolling')
    logp = np.log(prices[['MA', 'V']].astype(float))
    out = logp.copy()
    for col in ['zscore', 'residual', 'hedge_ratio', 'intercept',
                'coint_pvalue', 'spread_mean', 'spread_std']:
        out[col] = np.nan
    out['cointegrated'] = 0
    records = []
    if model == 'fixed':
        boundary = logp.index.searchsorted(pd.Timestamp(test_start))
        windows = [(0, boundary, boundary, len(logp))]
    else:
        windows = [(i-lookback, i, i, min(i+step, len(logp)))
                   for i in range(lookback, len(logp), step)]
    for start, end, first, last in windows:
        history, forward = logp.iloc[start:end], logp.iloc[first:last]
        if len(history) < 20 or forward.empty:
            raise ValueError('Insufficient training or evaluation observations')
        x, y = history[['MA']], history['V']
        regression = LinearRegression().fit(x, y)
        beta, alpha = float(regression.coef_[0]), float(regression.intercept_)
        p = float(coint(y, x['MA'], trend='c')[1])
        residual = y.to_numpy() - regression.predict(x)
        mean, std = float(residual.mean()), float(residual.std(ddof=0))
        eligible = bool(p < p_threshold and np.isfinite(std) and std > 0)
        estimates = dict(hedge_ratio=beta, intercept=alpha, coint_pvalue=p,
                         spread_mean=mean, spread_std=std)
        out.loc[forward.index, list(estimates)] = list(estimates.values())
        spread = forward['V'].to_numpy() - regression.predict(forward[['MA']])
        out.loc[forward.index, 'residual'] = spread
        if std > 0:
            out.loc[forward.index, 'zscore'] = (spread-mean)/std
        out.loc[forward.index, 'cointegrated'] = int(eligible)
        records.append(dict(train_start=history.index[0], train_end=history.index[-1],
                            forward_start=forward.index[0], forward_end=forward.index[-1],
                            cointegrated=int(eligible), **estimates))
    return out, pd.DataFrame(records)
