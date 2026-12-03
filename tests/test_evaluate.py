import unittest
from datetime import date
from pathlib import Path

from evaluate import (COST_SCENARIOS, FEE_SCENARIOS, buffered_utility_scores,
                      load_archived_signals, run_cost_sensitivity, run_fee_sensitivity,
                      run_strategy_variants, strategy_variants)


def signal(asof, target, tcn, utility, ma20, weight):
    return {
        "model": "tiny_tcn", "asof_date": asof, "target_date": target,
        "tcn_holds": tcn, "utility_holds": utility, "ma20": ma20,
        "utility_score": 0.6 if utility else 0.4, "breadth": None, "breadth5": None,
        "strategy_weight": weight, "fit_asof": asof, "max_training_label_date": asof,
    }


class EvaluationTest(unittest.TestCase):
    def test_legacy_archive_declares_its_close_return_target(self):
        records = load_archived_signals(Path(__file__).parents[1] / "results" / "signals.csv")
        self.assertTrue(all(r["prediction_target"] == "close_close" for r in records))
        self.assertIsInstance(records[0]["utility_score"], float)
        self.assertIsInstance(records[0]["tcn_holds"], bool)

    def setUp(self):
        self.rows = [
            {"date": date(2025, 1, 2), "open": 100.0, "close": 102.0},
            {"date": date(2025, 1, 3), "open": 103.0, "close": 101.0},
            {"date": date(2025, 1, 6), "open": 100.0, "close": 105.0},
        ]
        self.signals = [
            signal("2025-01-02", "2025-01-03", True, False, 100.0, 0.5),
            signal("2025-01-03", "2025-01-06", False, False, 102.0, 0.0),
        ]

    def test_strategy_variant_weights(self):
        variants = strategy_variants(self.rows, self.signals)
        self.assertEqual(list(variants), ["buy_hold", "ma20", "tcn_only", "utility_only",
                                          "utility_buffered", "dual_consensus", "dual_ma20",
                                          "full", "full_buffered"])
        self.assertEqual([rec["strategy_weight"] for rec in variants["buy_hold"]], [1.0, 1.0])
        self.assertEqual([rec["strategy_weight"] for rec in variants["ma20"]], [1.0, 0.0])
        self.assertEqual([rec["strategy_weight"] for rec in variants["tcn_only"]], [1.0, 0.0])
        self.assertEqual([rec["strategy_weight"] for rec in variants["utility_only"]], [0.0, 0.0])
        self.assertEqual([rec["strategy_weight"] for rec in variants["dual_consensus"]], [0.0, 0.0])
        self.assertEqual([rec["strategy_weight"] for rec in variants["dual_ma20"]], [0.5, 0.0])
        self.assertEqual([rec["strategy_weight"] for rec in variants["full"]], [0.5, 0.0])
        self.assertEqual([rec["strategy_weight"] for rec in variants["utility_buffered"]], [0.0, 0.0])
        self.assertEqual([rec["strategy_weight"] for rec in variants["full_buffered"]], [0.5, 0.0])

    def test_all_strategy_variants_pass_ledger_audit(self):
        metrics = run_strategy_variants(self.rows, self.signals)
        self.assertEqual(len(metrics), 9)
        benchmark = next(rec for rec in metrics if rec["name"] == "buy_hold")
        self.assertEqual(benchmark["excess_return_vs_buy_hold"], 0.0)
        for rec in metrics:
            self.assertEqual(rec["trading_days"], 2)
            self.assertGreater(rec["final_equity"], 0.0)

    def test_higher_fees_do_not_improve_fixed_strategy(self):
        metrics = run_fee_sensitivity(self.rows, self.signals)
        self.assertEqual([rec["fee_rate_each_side"] for rec in metrics], list(FEE_SCENARIOS))
        self.assertEqual(metrics[0]["fees_paid"], 0.0)
        self.assertGreater(metrics[1]["final_equity"], metrics[2]["final_equity"])
        self.assertGreater(metrics[0]["final_equity"], metrics[1]["final_equity"])
        self.assertLess(metrics[1]["fees_paid"], metrics[2]["fees_paid"])

    def test_buffer_retains_state_between_entry_and_exit(self):
        signals = [{"utility_score": v} for v in (0.55, 0.56, 0.50, 0.45, 0.44, 0.55, 0.56)]
        self.assertEqual(buffered_utility_scores(signals),
                         [False, True, True, True, False, False, True])
        for score in (float("nan"), float("inf"), -0.1, 1.1, None):
            with self.subTest(score=score), self.assertRaisesRegex(ValueError, "效用分数"):
                buffered_utility_scores([{"utility_score": score}])

    def test_cost_scenarios_include_adverse_slippage(self):
        self.signals[0]["strategy_weight"] = 1.0
        metrics = run_cost_sensitivity(self.rows, self.signals)
        actual = {(rec["fee_rate_each_side"], rec["slippage_rate_each_side"]): rec
                  for rec in metrics}
        self.assertEqual(set(actual), set(COST_SCENARIOS))
        self.assertGreater(actual[0.0005, 0.0]["final_equity"],
                           actual[0.0005, 0.0005]["final_equity"])
        self.assertGreater(actual[0.0005, 0.0005]["final_equity"],
                           actual[0.0005, 0.001]["final_equity"])


if __name__ == "__main__":
    unittest.main()
