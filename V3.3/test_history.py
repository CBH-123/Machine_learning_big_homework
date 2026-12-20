"""历史数据边界、时间顺序、仓位和结算的回归测试。"""
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from unittest.mock import patch

import walk
from evaluate import account
from policy import BASE, CANDIDATES, decide, original
from run import review_pass, source_hash
from verify import read, reconcile

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
V33 = "stable_carry_sector"


class HistoryTests(unittest.TestCase):
    def test_only_registered_history(self):
        self.assertEqual(set(walk.LIMITS), {"development", "review"})
        ends = {"development": ("2024-12-31", "2024-12-30"),
                "review": ("2025-10-09", "2025-10-08")}
        previous = {}
        for part, (cn, us) in ends.items():
            sources = walk.checked(part)
            allowed = {"index", "china", "us", "world"}
            if part == "development":
                allowed.add("tcn")
            self.assertEqual(set(sources), allowed)
            for key, path in sources.items():
                dates = [r["date"] for r in read(path)]
                self.assertEqual(dates, sorted(set(dates)))
                self.assertGreater(dates[0], previous.get(key, ""))
                self.assertEqual(dates[-1], us if key in {"world", "us"} else cn)
                previous[key] = dates[-1]
        with self.assertRaises(ValueError):
            walk.checked("future")

    def test_training_and_release_times(self):
        for part in ("development", "review"):
            folder = OUT / part
            for r in read(folder / "fits.csv"):
                self.assertLess(r["trained_through"], r["first_prediction"])
                self.assertEqual(r["close_label_end"], r["trained_through"])
                self.assertEqual(r["open_label_end"], r["trained_through"])
                self.assertLess(r["open_last_signal"], r["open_label_end"])
            for r in read(folder / "screens.csv"):
                year = date.fromisoformat(r["first_target"]).year
                self.assertLess(date.fromisoformat(r["last_input"]).year, year)
                if r["omit"] != "full":
                    self.assertLess(int(r["omit"]), year)
                self.assertEqual(len({v.split(".")[0] for v in r["indicators"].split("|")}), 3)
            for r in read(folder / "signals.csv"):
                self.assertLessEqual(r["trained_through"], r["last_cn"])
                self.assertLess(r["last_cn"], r["date"])
                self.assertLess(r["us_session"], r["date"])
                self.assertLess(r["assumed_us_bjt"], r["decision_bjt"])
        tcn = read(ROOT / "data/development/tcn.csv")
        self.assertEqual(len(tcn), 1699)
        self.assertTrue(all(r["trained_through"] < r["date"] for r in tcn))

    def test_same_day_price_is_unavailable(self):
        # 改写最后一天的境内行情，确认落盘先于取价，盘前预测和仓位保持不变。
        last = "2024-12-31"
        baseline = read(OUT / "development/signals.csv")[-1]
        calls = []
        take = walk.Tape.take
        with TemporaryDirectory() as tmp:
            def changed(tape):
                if tape.day == last and "tcn" not in Path(tape.stream.name).stem:
                    name = Path(tape.stream.name).stem
                    if name in ("index", "china"):
                        signal = read(Path(tmp) / "development/signals.csv")[-1]
                        self.assertEqual(signal["date"], last)
                        calls.append(name)
                        row = take(tape)
                        for key in row:
                            if key != "date" and row[key]:
                                row[key] = str(float(row[key]) * 1.75)
                        return row
                return take(tape)

            with patch.object(walk.Tape, "take", changed):
                (_, signals, bars), = walk.stream(Path(tmp), {"development": (BASE, V33)}, decide)
            self.assertEqual(calls, ["index", "china"])
            self.assertEqual(len(signals), 726)
            self.assertNotEqual(bars[-1]["open"], float(read(OUT / "development/daily.csv")[-1]["open"]))
            for key in ("blend_open", "close_ret", "gate", "shock", "v3_target", V33 + "_target"):
                self.assertAlmostEqual(float(baseline[key]), signals[-1][key], places=9)

    def test_risk_and_half_position(self):
        row = dict(close_ret=0., utility=0., index=0., sector=-1.1, rank=0., etf_z=0.,
                   gate=.002, volume63=0., shock=0., open_ret=0., blend_open=.001,
                   was_v3_long=1, veto_share=0.)
        self.assertEqual(original(row), 1.)
        self.assertEqual(decide(row, V33), .5)
        self.assertEqual(decide(dict(row, rank=.8), V33), 1.)
        carry = dict(row, sector=0.)
        self.assertEqual(original(carry), 0.)
        self.assertEqual(decide(carry, V33), .5)
        for case in (dict(was_v3_long=0), dict(gate=.001), dict(blend_open=0.), dict(veto_share=.5)):
            self.assertEqual(decide(carry | case, V33), 0.)
        for case in (dict(shock=1.51), dict(gate=-.003), dict(volume63=-1.51)):
            for r in (row, carry):
                self.assertEqual(decide(r | case, V33), 0.)

    def test_lock_and_decision(self):
        lock = ROOT / "development_lock.json"
        self.assertEqual(lock.read_bytes(), (OUT / "frozen.json").read_bytes())
        record = json.loads(lock.read_text("utf8"))
        self.assertEqual(record["source"], source_hash())
        self.assertEqual(record["winner"], V33)
        self.assertEqual(len(CANDIDATES), 15)
        review = read(OUT / "review/signals.csv")
        self.assertEqual({k for k in review[0] if k.endswith("_target")}, {"v3_target", V33 + "_target"})
        result = json.loads((OUT / "decision.json").read_text("utf8"))
        self.assertEqual(review_pass(result["review_differences"]), result["review_passed"])
        self.assertFalse(result["review_passed"])
        self.assertEqual(result["recommended"], BASE)

    def test_last_day_and_cash(self):
        bars = [dict(date=f"2024-01-0{i}", open=100., close=150.) for i in (2, 3)]
        _, curve, trades = account(bars, [0., 1.])
        self.assertFalse(trades)
        self.assertEqual(curve[-1]["equity"], 100000.)
        _, curve, trades = account(bars, [.5, 1.])
        self.assertEqual([x["side"] for x in trades], ["BUY", "SELL"])
        self.assertEqual(trades[-1]["time"], "15:00")
        self.assertEqual(curve[-1]["units"], 0.)
        self.assertGreater(reconcile(OUT / "comparable"), 0)


if __name__ == "__main__":
    unittest.main()

