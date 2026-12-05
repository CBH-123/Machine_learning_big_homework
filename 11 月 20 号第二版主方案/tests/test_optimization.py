import copy
import unittest
from datetime import date, timedelta

from threadpoolctl import threadpool_limits

import market_data
import optimize
import predictors
import tcn


class PredictorsTest(unittest.TestCase):
    def test_all_models_ignore_unavailable_future_labels(self):
        rows, _ = market_data.read_prices(market_data.ROOT / "data/raw/SZ#399006.txt")
        first, last = market_data.START, date(2025,10,14)
        rows = [r for r in rows if r["date"] <= last]
        changed = copy.deepcopy(rows)
        for row in changed:
            if row["date"] >= first:
                for field in market_data.FIELDS[1:]:
                    row[field] *= 1.5
        previous_threads = tcn.torch.get_num_threads()
        tcn.torch.set_num_threads(2)
        try:
            with threadpool_limits(limits=2):
                a = predictors.rolling_predictions(rows, first, last, epochs=1)
                b = predictors.rolling_predictions(changed, first, last, epochs=1)
        finally:
            tcn.torch.set_num_threads(previous_threads)
        self.assertEqual(a[0], b[0])
        self.assertEqual(a[0]["max_training_label_date"], "2025-10-09")
        self.assertEqual(a[0]["label_end_date"], "2025-10-13")
        self.assertIsNone(a[-1]["label_end_date"])
        for rec in a:
            self.assertAlmostEqual(rec["tcn_ensemble"], sum(rec[f"tcn_{s}"] for s in predictors.SEEDS)/3)
        metrics = predictors.prediction_metrics(rows, a, first, last)
        self.assertTrue(all(r["n_samples"] == 2 and r["n_unscored"] == 1 for r in metrics))

    def test_metrics_use_open_returns_instead_of_close_returns(self):
        rows = [{"date": date(2025,1,2), "open": 80.0, "close": 500.0},
                {"date": date(2025,1,3), "open": 100.0, "close": 10.0},
                {"date": date(2025,1,6), "open": 110.0, "close": 900.0}]
        records = [{"asof_date": str(a["date"]), "target_date": str(b["date"]),
                    **{name: 0.0 for name in predictors.MODELS}} for a,b in zip(rows, rows[1:])]
        metrics = predictors.prediction_metrics(rows, records, date(2025,1,3), date(2025,1,6))
        for rec in metrics:
            self.assertAlmostEqual(rec["return_mae"], 0.1)
            self.assertEqual(rec["n_samples"], 1)
            self.assertEqual(rec["n_unscored"], 1)


class SelectionTest(unittest.TestCase):
    def examples(self):
        records = []
        for name, score, drawdown in (("incumbent", .2, .1), ("new", .3, .15), ("risky", 2.0, .5)):
            for year in optimize.DEV_YEARS:
                records.append({"candidate": name, "year": year, "total_return": .05,
                                "max_drawdown": drawdown, "average_open_weight": .4,
                                "sharpe_rf_zero": score})
        totals = {name: {"total_return": .25, "gross_turnover_over_initial_capital": 30}
                  for name in ("incumbent", "new", "risky")}
        return records, totals

    def test_selection_respects_risk_constraints_and_keeps_tie_with_incumbent(self):
        records, totals = self.examples()
        name, ranking = optimize.choose_candidate(records, totals)
        self.assertEqual(name, "new")
        self.assertFalse(next(r["eligible"] for r in ranking if r["candidate"] == "risky"))
        for rec in records:
            if rec["candidate"] == "new":
                rec["sharpe_rf_zero"] = .2
        self.assertEqual(optimize.choose_candidate(records, totals)[0], "incumbent")

    def test_formal_period_is_forbidden_in_selection(self):
        records, totals = self.examples()
        records[0]["year"] = 2026
        with self.assertRaisesRegex(ValueError, "开发年度"):
            optimize.choose_candidate(records, totals)

    def test_relative_switch_cannot_read_current_close(self):
        rows, records = [], []
        for i in range(70):
            rows.append({"date": date(2025,1,1)+timedelta(days=i), "open": 100+i,
                         "close": 100+i+(.5 if i%2 else -.5)})
            if i >= 20:
                asof = str(rows[i-1]["date"])
                records.append({"asof_date": asof, "target_date": str(rows[i]["date"]),
                                "fit_asof": asof, "max_training_label_date": asof,
                                "both_100": float(i%2==0), "ridge": .95 if i%3 else 0.0})
        changed = copy.deepcopy(rows)
        changed[31]["close"] *= 4  # 2/1 收盘不能影响 2/1 开盘的月度切换。
        a = optimize.relative_plans(rows, records, window=4)
        b = optimize.relative_plans(changed, records, window=4)
        self.assertEqual(a[:12], b[:12])


if __name__ == "__main__":
    unittest.main()
