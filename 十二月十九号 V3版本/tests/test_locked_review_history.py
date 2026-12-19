"""附加历史试验，禁止用考核数据排行或回填未到期标签。"""
import unittest
from datetime import date, timedelta

import numpy as np

from experiments.locked_review import design, development


class HistoryTests(unittest.TestCase):
    def test_no_future_data_or_labels(self):
        rng = np.random.default_rng(17)
        n = 525
        values = rng.normal(size=(n, 9))
        days = [str(date(2023, 1, 1)+timedelta(days=i)) for i in range(n)]
        opening = np.exp(rng.normal(size=n)*.01)*100
        close = np.exp(rng.normal(size=n)*.01)*100
        j = 515
        model, trace = development.train(j, values, opening, close, days)
        self.assertEqual(trace["last_completed_close"], days[j-1])
        self.assertEqual(trace["last_open_pair_start"], days[j-2])
        self.assertEqual(trace["last_open_pair_end"], days[j-1])
        values[j+1:] *= -1200
        opening[j:] *= 15.
        close[j:] *= .1
        model2, _ = development.train(j, values, opening, close, days)
        np.testing.assert_array_equal(model.predict(values[j]), model2.predict(values[j]))

    def test_original_path_and_negative_guard(self):
        self.assertEqual(len(design.RULES), 36)
        self.assertEqual(len(set(q.name for q in design.RULES)), 36)
        item = dict(ridge=.0016, utility=.51, veto="", buy_reasons="price")
        self.assertEqual(development.decide(item, design.REFERENCE, -.01, -.01), (1, .0016))
        self.assertEqual(development.decide(dict(item, veto="volume"), design.REFERENCE, .05, .05)[0], 0)
        guard = design.Rule(.5, 15, True, True)
        self.assertEqual(development.decide(dict(item, buy_reasons="rank"), guard, -.01, -.01)[0], 0)
        self.assertEqual(development.decide(dict(item, utility=.1), guard, .004, .003)[0], 1)
        self.assertEqual(development.decide(dict(item, utility=.1), guard, .004, .002)[0], 0)

    def test_exclude_exam_and_validation_from_nomination(self):
        with self.assertRaises(ValueError):
            development.check_days(["2025-10-09", "2025-10-10"])
        with self.assertRaises(ValueError):
            development.check_days(["2024-01-02", "2025-01-02"], nominate=True)
        with self.assertRaises(ValueError):
            development.check_days(["2024-01-03", "2024-01-02"])
        development.check_days(["2024-12-31", "2025-10-09"])

    def test_disqualification_mandatory(self):
        base = dict(plain=[.04, .4], stressed=[.01, .3], drawdown=[.12, .10], mae=50., trades=100)
        good = dict(base, plain=[.09, .44], stressed=[.06, .34])
        self.assertEqual(development.causes(good, base), [])
        for k, v in dict(drawdown=[.121, .11], trades=111, mae=51., plain=[.04, .42],
                         stressed=[-.05, .50]).items():
            self.assertTrue(development.causes(dict(good, **{k: v}), base))
        self.assertTrue(development.causes(base, base))
