import json
import unittest
from statistics import median

from experiments.close_ensemble import KEYS
import compare
import strategy
from experiments import switch_review as sr


class SwitchReviewTest(unittest.TestCase):
    def test_confirm_both_directions_and_interrupted_votes(self):
        self.assertEqual(sr.confirm([False, True, False, False, True, False, True, True]),
                         [True, True, True, False, False, False, False, True])

    def test_relative_only_uses_last_504_completed_days(self):
        dual = [999.] + [0.]*504 + [100.]
        ridge = [0.]*506
        self.assertTrue(sr.relative(dual, ridge, 503))
        self.assertFalse(sr.relative(dual, ridge, 504))
        self.assertTrue(sr.relative(dual, ridge, 505))
        self.assertFalse(sr.relative(dual, ridge, 506))

    def test_future_market_never_changes_current_selection(self):
        prices, records = sr.read_inputs("history")
        end = next(i for i,r in enumerate(records) if r["target_date"] >= "2019-01-01")
        short = records[:end+1]
        full = sr.branches(prices,records[:end+25])
        changed = [dict(p) for p in prices]
        today = next(p for p in changed if str(p["date"]) == short[-1]["target_date"])
        today["close"] *= 1.1
        today["high"] = max(today["high"], today["close"])
        earlier = sr.branches(changed,short)
        for k in sr.RULES:
            self.assertEqual(full[k][:end+1],earlier[k])
            for a,b in zip(earlier[k],earlier[k][1:]):
                self.assertLessEqual(b["review_asof"],b["asof_date"])
                if b["flip"]:
                    self.assertNotEqual(a["target_date"][:7],b["target_date"][:7])

    def test_switch_comparisons_are_paired(self):
        for stage in ("history","course"):
            rows = strategy.read(sr.OUT/f"{stage}_differences.csv")
            self.assertTrue(all(int(r["vote_diff"])==0 for r in rows
                                if r["reference"]=="same_source_original"))
            if stage=="course":
                self.assertTrue(all(int(r["target_diff"])==0 for r in rows
                                    if r["reference"]=="same_source_original" and
                                    r["source"] in (sr.SINGLE,sr.MEAN)))
            else:
                sample = next(r for r in rows if r["period"]=="pre_course" and r["rule"]=="original"
                              and r["reference"]=="same_rule_default")
                self.assertEqual([int(sample[k]) for k in ("vote_diff","route_diff","target_diff")],
                                 [162,480,252])

    def test_archives_match_fixed_design_and_previous_benchmarks(self):
        for stage,periods in (("history",sr.HISTORY),("course",sr.COURSE)):
            record = json.loads((sr.OUT/f"{stage}_lock.json").read_text(encoding="utf-8"))
            self.assertEqual(record["protocol"],sr.protocol())
            for name,digest in record["results"].items():
                self.assertEqual(compare.file_hash(sr.OUT/name),digest)
            rows = strategy.read(sr.OUT/f"{stage}_metrics.csv")
            self.assertEqual(len(rows),len(sr.SOURCES)*len(sr.RULES)*len(periods))
            reference = sr.refit_reference(stage)
            for r in rows:
                if r["rule"] in ("original","dual_only"):
                    branch = sr.MAIN if r["rule"]=="original" else "dual_consensus"
                    sr.verify({k:float(r[k]) for k in KEYS},
                              reference[r["period"],r["source"],branch])

    def test_twenty_schedules_no_picking(self):
        rows = strategy.read(sr.OUT/"refit_offsets.csv")
        self.assertEqual([int(r["offset"]) for r in rows],list(range(20)))
        self.assertTrue(all(r["first_fit"] < "2025-10-10" for r in rows))
        self.assertAlmostEqual(median(float(r["net"]) for r in rows), .3068806261)
        self.assertAlmostEqual(float(rows[0]["net"]),.4068441127)

    def test_holdings_and_compounding(self):
        rows = strategy.read(sr.OUT/"course_overlap.csv")
        self.assertEqual([int(r["n"]) for r in rows],[47,18,17,169])
        self.assertEqual(sum(int(r["n"]) for r in rows),251)
        for r in strategy.read(sr.OUT/"course_bridge.csv"):
            self.assertAlmostEqual((1+float(r["gross"]))*float(r["fee_factor"])-1,float(r["net"]))


if __name__=="__main__":
    unittest.main()
