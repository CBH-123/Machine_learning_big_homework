import unittest
from datetime import date
from pathlib import Path

import torch

from baselines import prediction_metrics, zero_predictions
from features import START, read_prices
from run import decide
from tcn import rolling
from utility import utility_decisions


class OpenReturnPipelineTest(unittest.TestCase):
    def test_label_clock_survives_prediction_decision_and_evaluation(self):
        rows, _ = read_prices(Path(__file__).parents[1] / "data" / "SZ#399006.txt")
        end = date(2025, 10, 14)
        rows = [r for r in rows if r["date"] <= end]
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        try:
            forecasts, fits, _ = rolling(rows, START, end, torch.device("cpu"),
                                         epochs=1, target="open_open")
            # 去除预测时尚未知的未来行情，首个预测应完全相同。
            prefix = [r for r in rows if r["date"] <= START]
            truncated, _, _ = rolling(prefix, START, START, torch.device("cpu"),
                                       epochs=1, target="open_open")
        finally:
            torch.set_num_threads(previous_threads)

        self.assertAlmostEqual(forecasts[0]["predicted_return"],
                               truncated[0]["predicted_return"], places=14)
        self.assertEqual(fits[0]["max_training_label_date"], "2025-10-09")
        # 9/29 的持有区间为 9/30 开盘至 10/9 开盘；9/30 的答案尚未揭晓。
        self.assertEqual(fits[0]["last_training_asof"], "2025-09-29")
        scores = utility_decisions(rows, START, end)
        signals = decide(rows, forecasts, scores, {})
        self.assertEqual(len(signals), 3)
        self.assertEqual(signals[0]["label_end_date"], "2025-10-13")
        self.assertIsNone(signals[-1]["label_end_date"])
        self.assertTrue(all(r["prediction_target"] == "open_open" and
                            r["predicted_close"] is None for r in signals))
        for predictions in (signals, zero_predictions(rows, signals, target="open_open")):
            metrics = prediction_metrics(rows, predictions, target="open_open")
            self.assertEqual(metrics["n_samples"], 2)
            self.assertEqual(metrics["n_unscored"], 1)
            self.assertIsNone(metrics["price_mae_points"])


if __name__ == "__main__":
    unittest.main()
