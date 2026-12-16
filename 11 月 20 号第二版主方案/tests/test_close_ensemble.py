import unittest

import strategy
from experiments import close_ensemble as ex, close_seeds as train, review_evidence as evidence


class EnsembleTest(unittest.TestCase):
    def test_five_against_five_without_shared_seeds(self):
        from experiments.disjoint_votes import partitions
        pairs = list(partitions())
        self.assertEqual(len(set(pairs)), 126)
        for left, right in pairs:
            self.assertEqual(len(left), 5)
            self.assertFalse(set(left) & set(right))
            self.assertEqual(set(left) | set(right), set(ex.SEEDS))

    def test_averages_before_vote_with_original_buffer_and_block_reset(self):
        inputs, returns, close = [], [], {}
        for i, (a, b) in enumerate(((.003, -.0005), (0., .0006), (0., .0006), (-.01, .02))):
            day = str(i)
            inputs.append(dict(asof_date=day, target_date=str(i+1), utility_holds=i != 3))
            returns.append({"block": i//2, "asof_date": day, "target_date": str(i+1),
                            "2020": a, "2021": b})
            close[day] = 100.
        after = ex.rebuilt_records(inputs, returns, (2020, 2021), close)
        self.assertEqual([r["tcn_holds"] for r in after], [True, True, False, True])
        self.assertEqual([r[strategy.BASE] for r in after], [1., 1., 0., 0.])
        self.assertEqual(ex.rebuilt_records(inputs[:3], returns[:3], (2020, 2021), close), after[:3])

    def test_disagreement_is_pairwise_rate(self):
        self.assertAlmostEqual(ex.disagreement([[1, 0], [0, 0], [1, 0]]), 1/3)
        self.assertEqual(ex.disagreement([[1, 0], [1, 0]]), 0.)
        with self.assertRaises(ValueError):
            ex.disagreement([[True]])

    def test_switch_effects_add_up(self):
        from experiments.switch_attribution import effects
        a, b = ex.SINGLE, ex.MEAN
        result = effects({(a,a): .4, (b,a): .5, (a,b): .1, (b,b): .3})
        self.assertAlmostEqual(result["vote_change"], .15)
        self.assertAlmostEqual(result["vote_change"]+result["switch_change"], result["net_change"])

    def test_price_fields_never_change_the_trading_book(self):
        checks = strategy.read(ex.OUT/"unchanged_ledger.csv")
        self.assertEqual(len(checks), 24)
        for r in checks:
            for k in ("curve_identical", "trades_identical", "metrics_identical"):
                self.assertEqual(r[k], "True")
        prices = strategy.read(ex.OUT/"point_estimates.csv")
        self.assertEqual(len(prices), 1883+252)
        self.assertTrue(all(r["last_label"] <= r["fit_asof"] <= r["asof_date"] < r["target_date"]
                            for r in prices))

    def test_raw_archive_labels_and_changed_future(self):
        rows = train.load("history")
        self.assertLess(rows[-1]["target_date"], ex.COURSE["course"][0])
        rows[-1]["max_training_label_date"] = rows[-1]["target_date"]
        with self.assertRaises(ValueError):
            train.validate("history", rows)

    def test_promotion_cannot_be_determined_by_course(self):
        rows = [dict(model=m, branch=ex.MAIN, period=p, total_return=float(m == ex.MEAN),
                     max_drawdown=.1) for m in (ex.MEAN, ex.SINGLE) for p in ex.HISTORY]
        sens = [dict(period="pre_course", family=s, dual=.1, fallback=.1)
                for s in ("single", "leave_one_out")]
        before = ex.decide(rows, sens)
        self.assertEqual(before["historical_candidate"], ex.MEAN)
        rows.append(dict(rows[0], period="course", total_return=-.9))
        self.assertEqual(before, ex.decide(rows, sens))
        rows[0]["max_drawdown"] = .5
        self.assertEqual(ex.decide(rows, sens)["historical_candidate"], ex.SINGLE)

    def test_training_and_votes_match_published_result(self):
        course = train.load("course")
        self.assertEqual(len(course), 252)
        self.assertEqual(len({r["fit_asof"] for r in course}), 13)
        self.assertEqual(course[0]["fit_asof"], "2025-10-09")
        prices, signals = train.read_inputs("course")
        orders = ex.within(signals, ex.COURSE["course"])
        groups = evidence.group_votes(orders, {str(p["date"]): p["open"] for p in prices}, "course")
        self.assertEqual([r["intervals"] for r in groups], [65, 48, 80, 58])
        self.assertAlmostEqual(groups[0]["positive_fraction"], .6)
        self.assertEqual([r["changed"] for r in evidence.scale_check(orders)], [0, 71, 0])

    def test_frozen_selection_and_unchanged_default(self):
        self.assertIn(ex.check_history(), (ex.MEAN, ex.SINGLE))
        scores = strategy.read(ex.OUT/"course_results.csv")
        table = {r["model"]: r for r in scores if r["branch"] == ex.MAIN}
        for name in ("archive", ex.SINGLE):
            self.assertAlmostEqual(float(table[name]["total_return"]), .40684411271094)
            self.assertAlmostEqual(float(table[name]["max_drawdown"]), .06775887838047)
        self.assertEqual(len(ex.MEMBERS), 10)
        self.assertTrue(all(len(m) == 9 for m in ex.WITHOUT.values()))


if __name__ == "__main__":
    unittest.main()
