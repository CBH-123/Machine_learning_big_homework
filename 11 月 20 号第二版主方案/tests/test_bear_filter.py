import copy
from dataclasses import replace
from datetime import date, timedelta
import statistics
import unittest

import compare
import market_data
from risk import bear_filter
from settings import BEAR, COMPARISON_PERIODS
import strategy


def falling_market():
    rows = [{"date": date(2020, 1, 1)+timedelta(days=i),
             "open": 100*(.997**i),
             "close": 100*(.997**i)*(1.025 if i % 2 else .975)} for i in range(280)]
    orders = [{"asof_date": str(rows[i]["date"]), "target_date": str(rows[i+1]["date"]),
               "switched": True, "guard_active": False, "strategy_weight": .95}
              for i in range(250, 279)]
    return rows, orders


class BearFilterTest(unittest.TestCase):
    def test_real_trigger_preserves_inputs_and_requires_all_conditions(self):
        rows, orders = falling_market()
        before = copy.deepcopy((rows, orders))
        result = bear_filter(rows, orders)
        active = next(r for r in result if r["bear_filter_active"])
        self.assertEqual(active["strategy_weight"], 0.0)
        self.assertFalse(any(r["bear_filter_active"] for r in result[:2]))
        self.assertEqual((rows, orders), before)
        for key, value in (("switched", False), ("guard_active", True)):
            order = {**active, key: value, "strategy_weight": .875}
            filtered = bear_filter(rows, [order])[0]
            self.assertFalse(filtered["bear_filter_active"])
            self.assertEqual(filtered["strategy_weight"], .875)
        for config in (replace(BEAR, decline=.99), replace(BEAR, annual_volatility=100)):
            self.assertFalse(bear_filter(rows, [active], config)[0]["bear_filter_active"])

    def test_strict_decline_and_volatility_boundaries(self):
        close = [100., 100., 100., 110., 95.]
        rows = [{"date": date(2020, 1, 1)+timedelta(days=i), "close": price}
                for i, price in enumerate(close)]
        order = {"asof_date": str(rows[-1]["date"]), "target_date": "2020-01-06",
                 "switched": True, "guard_active": False, "strategy_weight": .95}
        config = replace(BEAR, momentum_window=4, trend_window=2, volatility_window=2,
                         sessions_per_year=1, decline=.05, annual_volatility=.1)
        self.assertFalse(bear_filter(rows, [order], config)[0]["bear_filter_active"])
        config = replace(config, decline=.049)
        self.assertTrue(bear_filter(rows, [order], config)[0]["bear_filter_active"])
        vol = statistics.stdev([110/100-1, 95/110-1])
        self.assertFalse(bear_filter(rows, [order], replace(config, annual_volatility=vol))[0]["bear_filter_active"])
        # The trend test includes equality: a one-close MA always equals that close.
        self.assertTrue(bear_filter(rows, [order], replace(config, trend_window=1))[0]["bear_filter_active"])
        rows[-2]["close"] = 90.
        self.assertFalse(bear_filter(rows, [order], config)[0]["bear_filter_active"])

    def test_current_and_future_closes_cannot_change_current_open_order(self):
        rows, orders = falling_market()
        original = bear_filter(rows, orders)
        active = next(r for r in original if r["bear_filter_active"])
        cutoff = active["target_date"]
        altered = copy.deepcopy(rows)
        for row in altered:
            if str(row["date"]) >= cutoff:
                row["close"] *= 20
        changed = bear_filter(altered, orders)
        self.assertEqual([r for r in original if r["target_date"] <= cutoff],
                         [r for r in changed if r["target_date"] <= cutoff])
        broken = {**orders[0], "target_date": orders[0]["asof_date"]}
        with self.assertRaisesRegex(ValueError, "成交日前"):
            bear_filter(rows, [broken])

    def test_archived_bear_markets_match_reference_and_share_cost_scenarios(self):
        rows, _ = market_data.read_prices(market_data.ROOT / "data/raw/SZ#399006.txt")
        rows = strategy.extension(rows)
        records = compare.load_inputs(compare.OUT / "input_signals.csv", compare.OUT / "input_manifest.json")
        plans = compare.comparison_plans(rows, records)
        filtered = bear_filter(rows, plans["final_guard"])
        self.assertEqual([r["strategy_weight"] for r in filtered],
                         [r["strategy_weight"] for r in plans["bear_upgrade"]])
        periods = {key: COMPARISON_PERIODS[key] for key in ("2018", "2022", "course")}
        metrics, costs, _, runs = compare.evaluate(rows, plans, periods)
        compare.verify_reference(metrics)
        self.assertTrue(all(next(r for r in metrics if r["phase"] == year and r["name"] == "bear_upgrade")
                            ["bear_weight_changed_days"] > 0 for year in ("2018", "2022")))
        for phase in periods:
            for name in ("final_guard", "bear_upgrade"):
                scenarios = [r for r in costs if r["phase"] == phase and r["name"] == name]
                self.assertEqual({(r["fee_rate_each_side"], r["slippage_rate_each_side"]) for r in scenarios}, set(compare.COSTS))
                self.assertEqual(len(scenarios), len(compare.COSTS))
        self.assertEqual(runs["course", "final_guard"]["curve"], runs["course", "bear_upgrade"]["curve"])
        self.assertEqual(runs["course", "final_guard"]["trades"], runs["course", "bear_upgrade"]["trades"])


if __name__ == "__main__":
    unittest.main()
