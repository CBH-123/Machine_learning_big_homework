import unittest
from datetime import date, timedelta

import numpy as np

import backtest
import features
import tcn
from experiments.factor_training import GROUPS, MaskedTCN
from experiments.research_evidence import factor_stats, vote_statistics
from experiments.timing import attribution, binary_metrics, random_schedules, stretches
from settings import TRADING


class ResearchEvidenceTest(unittest.TestCase):
    def test_mask_removes_entire_channel_even_for_earliest_lag(self):
        torch = tcn.torch
        with torch.random.fork_rng(devices=[]):
            model = MaskedTCN(GROUPS["candle"]).eval()
            x = torch.randn(2, len(features.FEATURE_NAMES), tcn.LOOKBACK)
            changed = x.clone()
            for k in GROUPS["candle"]:
                changed[:, features.FEATURE_NAMES.index(k), :] += 100
            with torch.no_grad():
                torch.testing.assert_close(model(x), model(changed), rtol=0, atol=0)
        self.assertCountEqual([f for group in GROUPS.values() for f in group], features.FEATURE_NAMES)

    def test_open_targets_stop_at_phase_end_and_use_the_signal_before_entry(self):
        opening = np.array([100., 110., 99., 118.8, 95.04])
        x = np.tile(np.array([.10,-.10,.20,-.20,9.])[:,None], (1,len(features.FEATURE_NAMES)))
        rows = factor_stats(x, np.arange(5.), opening)
        first = next(r for r in rows if r["label"]=="open_to_open")
        self.assertAlmostEqual(first["ic"], 1.)
        self.assertEqual(first["n"], 4)
        orders = [dict(tcn_holds=a,utility_holds=b) for a,b in ((0,0),(0,1),(1,0),(1,1),(1,1))]
        votes = vote_statistics(orders, opening)
        np.testing.assert_allclose([r["mean_return"] for r in votes], [.1,-.1,.2,-.2])
        self.assertEqual(sum(r["n"] for r in votes), 4)

    def test_randomization_keeps_lengths_trades_and_t_plus_one(self):
        w = [1,0,1,1,1,0,0,1,1,0,0,0]
        schedules = random_schedules(w, 50, 324)
        np.testing.assert_array_equal(schedules, random_schedules(w, 50, 324))
        self.assertGreater(len(np.unique(schedules,axis=0)), 1)
        for row in schedules:
            start, end = stretches(row)
            self.assertEqual(sorted(end-start), [1,2,3])
            self.assertEqual(row[-1], 0)
        with self.assertRaises(ValueError):
            random_schedules([0,1,1])
        with self.assertRaises(ValueError):
            random_schedules([.5,1,0])

    def test_synthetic_gaps_fees_initial_peak_and_last_close(self):
        days = [dict(date=date(2025,1,2)+timedelta(days=i),open=op,close=close)
                for i,(op,close) in enumerate([(100,80),(84,96),(109,111),(108,110),(104,117)])]
        w = np.array([1,1,0,1,0])
        orders = [dict(asof_date=str(d["date"]-timedelta(days=1)),target_date=str(d["date"]),
                       strategy_weight=float(b)) for d,b in zip(days,w)]
        spec = {"kind":"forecast_weight","name":"test"}
        engine = backtest.replay(days, orders, spec, rebalance_on_weight_change_only=True,
                                 capital=TRADING.capital)
        hold = backtest.replay(days, orders, {"kind":"fixed","name":"hold","weight":1.0},
                               rebalance_on_weight_change_only=True, capital=TRADING.capital)
        for k, values in binary_metrics(days, w[None,:]).items():
            self.assertAlmostEqual(values[0], engine["metrics"][k])
        result, trades = attribution(days, orders, engine, hold)
        self.assertEqual(len(trades), 2)
        self.assertAlmostEqual(result["without_best_1"], trades[1]["net_return"])
        self.assertAlmostEqual(result["missed_gains_log"], -np.log(117/104))
        self.assertAlmostEqual(result["avoided_losses_log"], -np.log(108/109))
