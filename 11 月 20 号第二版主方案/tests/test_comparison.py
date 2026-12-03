import copy
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from datetime import date, timedelta

import backtest
import compare
import market_data
import strategy


def fixtures():
    rows = []
    for i in range(30):
        price = 100.0 + i * 0.4
        rows.append({"date": date(2025, 1, 1) + timedelta(days=i), "open": price,
                     "close": price + 0.2, "high": price + 1.0, "low": price - 1.0,
                     "volume": 1000.0, "amount": price * 1000.0})
    records = []
    for i in range(20, 30):
        tcn, utility = i % 2 == 0, i % 3 == 0
        asof = str(rows[i - 1]["date"])
        records.append({"asof_date": asof, "target_date": str(rows[i]["date"]),
                        "fit_asof": asof, "max_training_label_date": asof,
                        "tcn_holds": tcn, "utility_holds": utility,
                        "both_100": float(tcn and utility), "ridge": 0.95 if i % 4 else 0.0})
    return rows, records


class ComparisonTest(unittest.TestCase):
    def test_cache_hash_is_portable_across_git_line_endings(self):
        with TemporaryDirectory() as directory:
            lf, crlf = Path(directory) / "lf.py", Path(directory) / "crlf.py"
            lf.write_bytes(b"a\nb\n")
            crlf.write_bytes(b"a\r\nb\r\n")
            self.assertEqual(compare.file_hash(lf), compare.file_hash(crlf))

    def test_strategies_share_sessions_and_low_exposure_is_initial_buy_hold(self):
        rows, records = fixtures()
        plans = compare.comparison_plans(rows, records)
        self.assertEqual(set(plans), set(compare.NAMES))
        self.assertEqual([r["strategy_weight"] for r in plans["tcn_only"]],
                         [float(r["tcn_holds"]) for r in records])
        self.assertEqual([r["strategy_weight"] for r in plans["utility_only"]],
                         [float(r["utility_holds"]) for r in records])
        periods = {"synthetic": (records[0]["target_date"], records[-1]["target_date"])}
        metrics, costs, yearly, runs = compare.evaluate(rows, plans, periods)
        self.assertEqual(len(metrics), 10)
        self.assertEqual(len(costs), 50)
        self.assertEqual(len(yearly), 10)
        for rec in metrics:
            self.assertEqual(rec["trading_days"], len(records))
            self.assertEqual(rec["initial_equity"], 100000)
            self.assertGreaterEqual(rec["gross_turnover_over_initial_capital"], 0.0)
        low = runs["synthetic", "buy_hold_25"]
        self.assertEqual([t["side"] for t in low["trades"]], ["BUY", "SELL"])
        self.assertAlmostEqual(low["curve"][1]["open_weight_after_trade"], 0.25)
        self.assertNotAlmostEqual(low["curve"][2]["open_weight_after_trade"], 0.25, places=5)
        self.assertEqual(low["curve"][1]["units"], low["curve"][2]["units"])

    def test_current_close_cannot_change_current_open_orders(self):
        rows, records = fixtures()
        plans = compare.comparison_plans(rows, records)
        changed_rows = copy.deepcopy(rows)
        changed_rows[22]["close"] *= 4
        changed = compare.comparison_plans(changed_rows, records)
        for name in plans:
            self.assertEqual(plans[name][:3], changed[name][:3], name)
            a = compare.audited_run(rows, name, plans[name])
            b = compare.audited_run(changed_rows, name, changed[name])
            day = str(rows[22]["date"])
            self.assertEqual([t for t in a["trades"] if t["date"] <= day],
                             [t for t in b["trades"] if t["date"] <= day], name)

    def test_partial_targets_account_for_fees_and_slippage(self):
        rows, records = fixtures()
        orders = [{**r, "strategy_weight": w} for r, w in zip(records[:4], (0.5, 0.25, 0.75, 0.0))]
        normal = compare.audited_run(rows, "partial", orders)
        slipped = compare.audited_run(rows, "partial", orders, slippage_rate=0.001)
        for mark, weight in zip(slipped["curve"][1:], (0.5, 0.25, 0.75, 0.0)):
            self.assertAlmostEqual(mark["open_weight_after_trade"], weight)
        self.assertLess(slipped["metrics"]["final_equity"], normal["metrics"]["final_equity"])
        broken = copy.deepcopy(slipped)
        broken["curve"][1]["cash"] += 1
        with self.assertRaisesRegex(ValueError, "closing marks"):
            backtest.verify_consensus_ledger(rows, orders, broken)
        with self.assertRaisesRegex(ValueError, "滑点"):
            compare.audited_run(rows, "partial", orders, slippage_rate=float("nan"))

    def test_missing_session_is_rejected(self):
        rows, records = fixtures()
        plans = compare.comparison_plans(rows, records)
        plans["tcn_only"].pop(3)
        periods = {"synthetic": (records[0]["target_date"], records[-1]["target_date"])}
        with self.assertRaisesRegex(ValueError, "交易日不完整"):
            compare.evaluate(rows, plans, periods)

    def test_t_plus_one_preserves_old_sellable_lots(self):
        first, second = date(2025, 1, 2), date(2025, 1, 3)
        account = market_data.LongOnlyT1Account(1000, [first, second])
        account.buy(first, 100, 2)
        with self.assertRaisesRegex(ValueError, r"T\+1"):
            account.sell(first, 100, 1)
        account.buy(second, 100, 1)
        account.sell(second, 100, 2)
        self.assertEqual(account.units, 1)
        self.assertEqual(account.sellable(second), 0)
        with self.assertRaisesRegex(ValueError, r"T\+1"):
            account.sell(second, 100, 1)


class FrozenReferenceTest(unittest.TestCase):
    def test_raw_models_ignore_future_market_data(self):
        rows, _ = market_data.read_prices(market_data.ROOT / "data/raw/SZ#399006.txt")
        changed = copy.deepcopy(rows)
        for row in changed:
            if row["date"] >= market_data.START:
                for key in market_data.FIELDS[1:]:
                    row[key] *= 1.5
        first = market_data.START
        a = strategy.forecasts(rows, str(first), str(first))
        b = strategy.forecasts(changed, str(first), str(first))
        self.assertEqual(a, b)
        a = strategy.utility_model.utility_decisions(rows, first, first)
        b = strategy.utility_model.utility_decisions(changed, first, first)
        self.assertEqual(a, b)
        previous_threads = compare.tcn.torch.get_num_threads()
        compare.tcn.torch.set_num_threads(2)
        try:
            a, fits, _ = compare.tcn.rolling(rows, first, first, compare.tcn.torch.device("cpu"), epochs=1)
            b, _, _ = compare.tcn.rolling(changed, first, first, compare.tcn.torch.device("cpu"), epochs=1)
        finally:
            compare.tcn.torch.set_num_threads(previous_threads)
        self.assertEqual(a, b)
        self.assertLessEqual(fits[0]["max_training_label_date"], fits[0]["fit_asof"])
        self.assertLess(fits[0]["fit_asof"], str(first))

    def test_archived_models_keep_original_course_result(self):
        rows, _ = market_data.read_prices(market_data.ROOT / "data/raw/SZ#399006.txt")
        rows = strategy.extension(rows)
        records = compare.load_inputs(compare.OUT / "input_signals.csv", compare.OUT / "input_manifest.json")
        plans = compare.comparison_plans(rows, records)
        metrics, _, _, _ = compare.evaluate(rows, plans, {"course": strategy.PERIODS["course"]})
        compare.verify_reference(metrics)
        final = next(r for r in metrics if r["name"] == "final_guard")
        dual = next(r for r in metrics if r["name"] == "dual_consensus")
        self.assertEqual(final["guard_active_days"], 0)
        self.assertAlmostEqual(final["total_return"], dual["total_return"])
        self.assertEqual(final["first_session"], "2025-10-10")
        self.assertEqual(final["last_session"], "2026-10-23")


if __name__ == "__main__":
    unittest.main()
