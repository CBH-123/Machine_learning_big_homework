"""核账程序反例。"""
import unittest
import numpy as np
from experiments.locked_review import compare


class ReconciliationTest(unittest.TestCase):
    def test_order_check_rejects_incorrect_fee_time_or_same_day_sale(self):
        rows = [dict(day="2025-10-10", side="BUY", price="100", fee=".5", units="10", time="09:30"),
                dict(day="2025-10-13", side="SELL", price="105", fee=".525", units="10", time="09:30")]
        old = [dict(q, date=q["day"], signal_bjt=q["day"]+" 09:00") for q in rows]
        self.assertLess(compare.orders(rows, old)["max_fee_error"], 1e-9)
        with self.assertRaises(ValueError):
            compare.orders(rows, [dict(old[0], fee="0"), old[1]])
        with self.assertRaises(ValueError):
            compare.orders(rows, [dict(old[0], signal_bjt=old[0]["date"]+" 09:32"), old[1]])
        with self.assertRaises(ValueError):
            compare.orders([rows[0], dict(rows[1], day="2025-10-10")],
                           [old[0], dict(old[1], date="2025-10-10", signal_bjt="2025-10-10 09:00")])

    def test_price_errors_correct_and_missing_label_cannot_poison(self):
        q = compare.quality(np.array([100., 120.]), np.array([105., 115.]), np.array([110., 125.]))
        self.assertAlmostEqual(q["accuracy"], .5)
        self.assertAlmostEqual(q["mae"], 7.5)
        self.assertAlmostEqual(q["rmse"], (125/2)**.5)
        self.assertAlmostEqual(q["naive_mae"], 7.5)
        with self.assertRaises(ValueError):
            compare.quality(np.array([100., 120.]), np.array([105., 115.]), np.array([110., np.nan]))

    def test_block_intervals_are_deterministic(self):
        d = compare.interval(np.array([.15]*252))
        self.assertAlmostEqual(d[0], .15)
        self.assertAlmostEqual(d[1], .15)
