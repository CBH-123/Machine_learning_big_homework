"""仅使用历史分区的输入、指标、评分和时间边界测试。"""
from datetime import date
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.locked_walk import data, inputs, selection, strategy, learn


class HistoricalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prices, cls.cn, cls.us, cls.world = data.history()
        cls.frames = inputs.historical(cls.prices, cls.cn, cls.us)

    def test_history_only(self):
        self.assertEqual(str(self.prices[-1]["date"]), data.CUTOFF)
        self.assertEqual(self.cn[-1]["date"], data.CUTOFF)
        self.assertEqual(self.us[-1]["date"], "2025-10-08")
        self.assertEqual(self.world[-1]["date"], "2025-10-08")
        self.assertEqual(len(self.prices), 3728)
        self.assertEqual(len([q for q in self.prices if q["date"].year >= 2023]), 668)

    def test_forbid_later_prices(self):
        for key in data.NAMES:
            with self.assertRaises(ValueError):
                data.validate([{"date": data.FIRST}], key)
        with self.assertRaises(ValueError):
            data.validate([{"date": data.CUTOFF}], "world.csv")
        with self.assertRaises(ValueError):
            selection.assess([{"date": date.fromisoformat(data.FIRST)}],
                             [{"target_date": data.FIRST}])
        with self.assertRaises(ValueError):
            selection.screen_history(self.prices, [], self.world + [{"date": data.CUTOFF}])

    def test_read_forecasts_rejects_future(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"predictions.csv"
            path.write_text(f"target_date,max_label_date,fit_asof,china_close_date,us_session\n"
                            f"{data.CUTOFF},{data.FIRST},{data.CUTOFF},2025-09-30,2025-10-08\n",
                            encoding="utf-8")
            with self.assertRaises(ValueError):
                selection.read_forecasts(path, self.prices[-1:])

    def test_historical_same_as_day_by_day(self):
        for k in (0, 1, 19, 65, 133, 246, 501, 665):
            j = len(self.prices)-k-1
            day = self.prices[j]["date"]
            row = inputs.next_input(self.prices[:j], self.cn[:-k-1],
                                    [q for q in self.us if q["date"] < str(day)], day)
            prev = self.frames[j]
            for name in ("day", "asof", "us_session", "ready"):
                self.assertEqual(prev[name], row[name])
            for name in ("x", "gate", "index", "sector", "etf", "spread",
                         "style", "rank", "volume63", "volume126"):
                np.testing.assert_allclose(row[name], prev[name], rtol=1e-12, atol=1e-12)

    def test_rolling_cutoff_and_known_targets(self):
        j = len(self.prices)-16
        row = self.frames[j]
        fitted = learn.fit(self.prices[:j], self.frames[:j], None, models=("ridge",))
        trace = fitted.trace
        self.assertEqual(trace["last_open_signal"], str(self.prices[j-2]["date"]))
        self.assertEqual(trace["last_open_label"], str(self.prices[j-1]["date"]))
        self.assertEqual(trace["last_price_target"], trace["last_open_label"])
        self.assertEqual(trace["n_close"], 1260)
        result = fitted.predict(row, self.frames[:j])
        self.assertLess(result["fit_asof"], result["target_date"])
        with self.assertRaises(ValueError):
            fitted.predict(self.frames[j-1], self.frames[:j-1])

    def test_date_rejected_on_unavailable_features(self):
        with self.assertRaises(ValueError):
            inputs.next_input(self.prices, self.cn, self.us, self.prices[-1]["date"])
        with self.assertRaises(ValueError):
            inputs.next_input(self.prices[:-4], self.cn[:-4], self.us, self.prices[-4]["date"])

    def test_unique_candidates_and_clock(self):
        choices = list(strategy.candidates())
        self.assertEqual(len(choices), 375)
        self.assertEqual(len(choices), len({p.code for p in choices}))
        self.assertEqual(set(p.model for p in choices), set(learn.MODELS))
        self.assertEqual(learn.CLOCK, 20)
        self.assertEqual(len(learn.SEEDS), 10)

    def test_score_penalizes_drawdown_and_weakest_year(self):
        def item(growth, dd=.08):
            return dict(days=252, net_return=np.expm1(growth), max_drawdown=dd)
        base = strategy.objective([item(.2)] * 3)
        self.assertGreater(base, strategy.objective([item(.2), item(.2), item(.2, .18)]))
        self.assertGreater(base, strategy.objective([item(.1), item(.2), item(.3)]))


if __name__ == "__main__":
    unittest.main()
