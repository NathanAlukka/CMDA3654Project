"""Offline behavioral checks: python3 -m unittest discover -s project."""
import unittest
import numpy as np
import pandas as pd
from strategy import make_signals
from backtesting import run_backtest


class StrategyChecks(unittest.TestCase):
    def frame(self, z, ma=None):
        n=len(z)
        return pd.DataFrame(dict(MA=np.log(ma if ma is not None else np.full(n,100.)),
            V=np.log(np.full(n,100.)),zscore=z,cointegrated=1,hedge_ratio=1.),
            index=pd.bdate_range('2023-01-02',periods=n))

    def test_delayed_execution_and_pnl(self):
        frame=self.frame([-2,-2,-2,0,0,0], [100,100,110,110,110,110])
        bt, _, trades=run_backtest(frame,cost_bps=0)
        self.assertEqual(bt.iloc[0].shares_MA,0)
        self.assertAlmostEqual(bt.iloc[1].shares_MA,-500)
        self.assertAlmostEqual(bt.iloc[2].net_pnl,-5000)
        self.assertEqual(trades.iloc[0].exit_reason,'reversion')
        self.assertAlmostEqual(trades.net_pnl.sum(),bt.portfolio_value.iloc[-1]-100000)

    def test_costs_and_terminal_close(self):
        bt, _, trades=run_backtest(self.frame([-2]*6),cost_bps=5)
        self.assertEqual(len(trades),1)
        self.assertAlmostEqual(bt.transaction_cost.sum(),100)
        self.assertAlmostEqual(bt.portfolio_value.iloc[-1],99900)
        self.assertEqual(trades.iloc[0].exit_reason,'test_end')
        self.assertEqual(bt.iloc[-1].shares_MA,0)

    def test_stop_blocks_reentry(self):
        bt, _, trades=run_backtest(self.frame([-2,-5,-2,-2,0,-2,-2,-2]),cost_bps=0)
        self.assertEqual(trades.iloc[0].exit_reason,'stop')
        self.assertEqual(bt.iloc[3].position_y,0)
        self.assertEqual(len(trades),2)

    def test_ineligible_and_no_trade(self):
        frame=self.frame([-2]*6); frame.loc[frame.index[2]:,'cointegrated']=0
        _, _, trades=run_backtest(frame)
        self.assertEqual(trades.iloc[0].exit_reason,'ineligible')
        bt,summary,trades=run_backtest(self.frame([0]*6))
        self.assertTrue(trades.empty)
        self.assertEqual(bt.portfolio_value.iloc[-1],100000)

    def test_hedge_sizing_and_frozen_shares(self):
        frame=self.frame([-2]*7)
        frame['hedge_ratio']=2.
        frame.loc[frame.index[2]:,'hedge_ratio']=.5
        bt, _, trades=run_backtest(frame,cost_bps=0)
        self.assertAlmostEqual(bt.iloc[1].shares_MA/bt.iloc[1].shares_V,-2)
        self.assertAlmostEqual(bt.iloc[2].shares_MA,bt.iloc[1].shares_MA)
        self.assertAlmostEqual(trades.iloc[0].hedge_ratio,2)

    def test_holding_limit_and_initial_cost_drawdown(self):
        bt, _, trades=run_backtest(self.frame([-2]*7),max_holding=2)
        self.assertEqual(trades.iloc[0].exit_reason,'max_holding')
        self.assertEqual(trades.iloc[0].holding_days,2)
        self.assertLess(bt.iloc[1].drawdown,0)
        self.assertAlmostEqual(trades.net_pnl.sum(),bt.net_pnl.sum())

    def test_past_only_and_fixed_freeze(self):
        rng=np.random.default_rng(3654)
        x=5+np.cumsum(rng.normal(0,.01,350))
        prices=pd.DataFrame({'MA':np.exp(x),'V':np.exp(.4+1.1*x+rng.normal(0,.002,350))},
                            index=pd.bdate_range('2020-01-01',periods=350))
        a, diag=make_signals(prices)
        changed=prices.copy(); changed.iloc[200:]*=1.2
        b,_=make_signals(changed)
        pd.testing.assert_frame_equal(a.iloc[:200],b.iloc[:200])
        self.assertTrue((diag.train_end<diag.forward_start).all())
        cutoff=prices.index[200]
        a,_=make_signals(prices,model='fixed',test_start=cutoff)
        b,_=make_signals(changed,model='fixed',test_start=cutoff)
        np.testing.assert_allclose(a.hedge_ratio.iloc[200:],b.hedge_ratio.iloc[200:])


if __name__=='__main__': unittest.main()
