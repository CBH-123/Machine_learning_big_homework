"""实际交易日的可见行情边界。测试错误信号是否会被挡住。"""
from pathlib import Path
import tempfile
import unittest

from experiments.locked_review import boundary


class QuoteBoundaryTest(unittest.TestCase):
    def setUp(self):
        self.fake = [
            {"date": day, "open": str(i), "high": str(i+1), "low": str(i-1), "close": str(i),
             "volume": str(8*i), "amount": str(100*i)}
            for i, day in enumerate(("2025-10-09", "2025-10-10", "2025-10-13"), 9)
        ]

    def test_domestic_today_is_fictitious_prior_days_match(self):
        a = boundary.hide(self.fake, "2025-10-10", False)
        self.assertEqual(len(a), 2)
        self.assertEqual(a[0], self.fake[0])
        self.assertEqual(a[1]["date"], "2025-10-10")
        self.assertNotEqual(a[1]["open"], self.fake[1]["open"])
        changed = [self.fake[0], {**self.fake[1], "open": "9876", "volume": "4"}]
        self.assertEqual(a, boundary.hide(changed, "2025-10-10", False))
        self.assertEqual(len(boundary.hide(changed, "2025-10-10", True)), 1)
        first = boundary.hide(self.fake, "2025-10-09", False, self.fake[0])
        self.assertEqual(len(first), 1)
        self.assertNotEqual(first[0]["open"], self.fake[0]["open"])

    def test_must_fail_if_decision_uses_todays_open(self):
        a = {"target_date": "2025-10-13", "buy_reasons": "etf", "target": "1"}
        self.assertTrue(boundary.exact([a], [a], 1))
        with self.assertRaisesRegex(ValueError, "2025-10-13.*target"):
            boundary.exact([a], [dict(a, target="0")], 1)
        with self.assertRaises(ValueError):
            boundary.exact([a], [a, a], 1)

    def test_must_write_decision_before_reading_prices(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder)/"signals.csv"
            with self.assertRaises(ValueError):
                boundary.require_written(file, "2025-10-10", 1)
            file.write_text("target_date,target,decision_bjt\n2025-10-10,1,2025-10-10 09:00\n", encoding="utf-8")
            boundary.require_written(file, "2025-10-10", 1)
            with self.assertRaises(ValueError):
                boundary.require_written(file, "2025-10-13", 2)
