import unittest

import numpy as np
import torch

import settings
import strategy
import tcn
from experiments import architecture_comparison as comparison
from experiments import architecture_training as training
from experiments import parallel_ensemble as parallel


class ArchitectureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = training.load()

    def test_actual_fit_cannot_see_target_close(self):
        prices, _, _ = self.data
        start = settings.MARKET.start
        prefix = [r for r in prices if r["date"] <= start]
        changed = prefix[:-1] + [dict(prefix[-1], close=prefix[-1]["close"]*2, high=prefix[-1]["high"]*2)]
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        for name, factory in training.MODELS.items():
            with self.subTest(name=name):
                forecasts = [tcn.rolling(rows, start, start, torch.device("cpu"), epochs=1,
                                         model_factory=factory, model_name=name)[0]
                             for rows in (prefix, changed)]
                self.assertEqual(forecasts[0], forecasts[1])
                self.assertEqual(forecasts[0][0]["fit_asof"], "2025-10-09")

    def test_training_dates_and_bad_forecasts(self):
        prices, archive, raw = self.data
        self.assertEqual(len(raw), 2623)
        self.assertEqual(len({r["fit_asof"] for r in raw}), 133)
        self.assertEqual(len(training.JOBS), 8)
        for field, value in (("max_training_label_date", raw[0]["target_date"]),
                             ("fit_asof", raw[0]["target_date"]), ("transformer_2026", "nan")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                training.validate([{**raw[0], field: value}, *raw[1:]], prices, archive)

    def test_same_seed_average_and_separate_account(self):
        prices, archive, raw = self.data
        variants = [v for v in parallel.variants() if v[1] == 2026]
        summary, daily = comparison.evaluate(self.data, variants)
        course = [r for r in raw if r["block"] == "course"]
        close = {str(r["date"]): r["close"] for r in prices}
        reference = [r for r in archive if r["target_date"] >= str(settings.MARKET.start)]
        actual = [r for r in daily if r["model"] == "parallel"]
        expected = []
        for r, a, ref in zip(course, actual, reference, strict=True):
            self.assertEqual(a["target_date"], r["target_date"])
            self.assertEqual(a["utility_vote"], ref["utility_holds"])
            value = (float(r["tcn_2026"]) + float(r["transformer_2026"])) / 2
            self.assertAlmostEqual(a["predicted_close"], close[r["asof_date"]]*(1+value))
            expected.append({"predicted_return": value})
        self.assertEqual([r["price_vote"] for r in actual],
                         [r["strategy_weight"] for r in strategy.weighted_forecasts(expected, "buffer")])
        self.assertEqual(len(actual), 252)
        baseline = next(r for r in summary if r["model"] == "tcn" and r["period"] == "course"
                        and r["branch"] == "full")
        self.assertAlmostEqual(baseline["total_return"], .4068441127109428)
        self.assertAlmostEqual(baseline["max_drawdown"], .06775887838047012)
        self.assertEqual(baseline["fallback_days"], 0)
        self.assertEqual(sum(r["ridge"] for r in actual), 252)

    def test_all_course_ledgers_match_the_published_metrics(self):
        prices, _, _ = self.data
        dates = [str(r["date"]) for r in prices if r["date"] >= settings.MARKET.start]
        for directory in (comparison.OUT, parallel.OUT):
            daily = strategy.read(directory / "course_daily.csv")
            rows = strategy.read(directory / "summary.csv")
            for row in rows:
                if row["period"] != "course" or row["branch"] != "full":
                    continue
                if directory == parallel.OUT and row["model"] != "parallel":
                    continue
                book = [r for r in daily if (r["model"], r["seed"]) == (row["model"], row["seed"])]
                self.assertEqual([r["target_date"] for r in book], dates)
                equity = np.array([settings.TRADING.capital, *(float(r["equity"]) for r in book)])
                self.assertAlmostEqual(equity[-1]/equity[0]-1, float(row["total_return"]))
                self.assertAlmostEqual(max(1-equity/np.maximum.accumulate(equity)), float(row["max_drawdown"]))

    def test_overlap_uses_actual_open_exposure_and_omits_last_day(self):
        prices, _, _ = self.data
        rows = strategy.read(comparison.OUT / "course_daily.csv") + strategy.read(parallel.OUT / "course_daily.csv")
        daily = [dict(r, seed=int(r["seed"]), open_weight=float(r["open_weight"])) for r in rows]
        results = parallel.overlap(daily, prices)
        self.assertEqual([{k: str(v) for k, v in r.items()} for r in results],
                         strategy.read(parallel.OUT / "course_overlap.csv"))
        for seed in training.SEEDS:
            self.assertEqual(sum(r["intervals"] for r in results if r["seed"] == seed), 251)
        with self.assertRaises(ValueError):
            parallel.overlap(daily[:-1], prices)


if __name__ == "__main__":
    unittest.main()
