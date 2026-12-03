import copy
import unittest
from datetime import date
from pathlib import Path

import numpy as np

from baselines import prediction_metrics, rolling_ridge, zero_predictions
from features import START, read_prices


class RollingRidgeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, _ = read_prices(Path(__file__).parents[1] / "data" / "SZ#399006.txt")

    def test_time_boundaries_and_future_independence(self):
        original = rolling_ridge(self.rows, START, START)
        self.assertEqual(len(original), 1)
        prediction = original[0]
        self.assertEqual(prediction["target_date"], str(START))
        self.assertEqual(prediction["n_train"], 1260)
        self.assertLessEqual(prediction["max_training_label_date"], prediction["fit_asof"])
        self.assertLessEqual(prediction["fit_asof"], prediction["asof_date"])
        self.assertTrue(np.isfinite(prediction["predicted_return"]))

        changed_rows = copy.deepcopy(self.rows)
        for row in changed_rows:
            if str(row["date"]) > prediction["asof_date"]:
                for key in ("open", "high", "low", "close", "volume", "amount"):
                    row[key] *= 7.0
        changed = rolling_ridge(changed_rows, START, START)
        self.assertAlmostEqual(prediction["predicted_return"], changed[0]["predicted_return"], places=14)

    def test_open_open_does_not_train_on_target_day_open(self):
        original = rolling_ridge(self.rows, START, START, target="open_open")[0]
        target_index = next(i for i, row in enumerate(self.rows) if row["date"] == START)
        changed_rows = copy.deepcopy(self.rows)
        # 只改预测发出后才会公布的成交日开盘价，不能改变已有预测。
        changed_rows[target_index]["open"] *= 1.25
        changed = rolling_ridge(changed_rows, START, START, target="open_open")[0]
        truncated = rolling_ridge(self.rows[:target_index + 1], START, START, target="open_open")[0]

        self.assertEqual(original["prediction_target"], "open_open")
        self.assertIsNone(original["predicted_close"])
        self.assertEqual(original["label_end_date"], str(self.rows[target_index + 1]["date"]))
        self.assertIsNone(truncated["label_end_date"])
        self.assertEqual(original["n_train"], 1260)
        self.assertLessEqual(original["max_training_label_date"], original["fit_asof"])
        self.assertAlmostEqual(original["predicted_return"], changed["predicted_return"], places=14)
        self.assertAlmostEqual(original["predicted_return"], truncated["predicted_return"], places=14)


class PredictionMetricsTest(unittest.TestCase):
    def test_zero_return_baseline(self):
        rows = [
            {"date": date(2025, 1, 2), "close": 100.0},
            {"date": date(2025, 1, 3), "close": 110.0},
            {"date": date(2025, 1, 6), "close": 99.0},
        ]
        signals = [
            {"model": "any", "asof_date": "2025-01-02", "target_date": "2025-01-03"},
            {"model": "any", "asof_date": "2025-01-03", "target_date": "2025-01-06"},
        ]
        forecasts = zero_predictions(rows, signals)
        self.assertEqual([rec["predicted_close"] for rec in forecasts], [100.0, 110.0])
        metrics = prediction_metrics(rows, forecasts)
        self.assertEqual(metrics["model"], "zero_return")
        self.assertEqual(metrics["n_samples"], 2)
        self.assertAlmostEqual(metrics["return_mae"], 0.1)
        self.assertAlmostEqual(metrics["price_mae_points"], 10.5)
        self.assertEqual(metrics["direction_accuracy"], 0.5)

    def test_open_open_scores_next_open_and_leaves_final_label_unscored(self):
        rows = [
            {"date": date(2025, 1, 2), "open": 80.0, "close": 100.0},
            {"date": date(2025, 1, 3), "open": 100.0, "close": 500.0},
            {"date": date(2025, 1, 6), "open": 110.0, "close": 50.0},
        ]
        signals = [
            {"asof_date": "2025-01-02", "target_date": "2025-01-03"},
            {"asof_date": "2025-01-03", "target_date": "2025-01-06"},
        ]
        forecasts = zero_predictions(rows, signals, target="open_open")
        self.assertEqual([r["label_end_date"] for r in forecasts], ["2025-01-06", None])
        self.assertTrue(all(r["predicted_close"] is None for r in forecasts))
        metrics = prediction_metrics(rows, forecasts, target="open_open")
        self.assertEqual(metrics["n_samples"], 1)
        self.assertEqual(metrics["n_unscored"], 1)
        self.assertAlmostEqual(metrics["return_mae"], 0.1)
        self.assertAlmostEqual(metrics["return_rmse"], 0.1)
        self.assertIsNone(metrics["price_mae_points"])
        self.assertIsNone(metrics["price_rmse_points"])

        pending = prediction_metrics(rows[:2], forecasts[:1], target="open_open")
        self.assertEqual(pending["n_samples"], 0)
        self.assertEqual(pending["n_unscored"], 1)
        self.assertIsNone(pending["return_mae"])
        self.assertIsNone(pending["direction_accuracy"])

        with self.assertRaisesRegex(ValueError, "评估口径"):
            prediction_metrics(rows, forecasts, target="close_close")
        forecasts[0]["label_end_date"] = "2025-01-07"
        with self.assertRaisesRegex(ValueError, "标签结束日"):
            prediction_metrics(rows, forecasts, target="open_open")


if __name__ == "__main__":
    unittest.main()
