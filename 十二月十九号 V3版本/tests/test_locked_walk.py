"""正式考核的复核。全程只运行历史排名第一的策略。"""
from contextlib import redirect_stdout
from decimal import Decimal
from io import StringIO
import json
import math
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.locked_walk import audit, data, freeze, guide, learn, replay, selection
from experiments.overnight_reversal import market

HISTORY = data.OUTPUT / "selection"
COURSE = data.OUTPUT / "course"


def table(name):
    return market.read_csv(COURSE / f"{name}.csv")


class CourseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.policy, cls.picks, cls.signature = freeze.verify(HISTORY)
        cls.summary = json.loads((COURSE / "summary.json").read_text(encoding="utf-8"))
        cls.rows = [data.parse_price(r) for r in data.csv_rows(data.EXAM / "index.csv")]
        cls.fits, cls.signals = table("fits"), table("signals")

    def test_result_integrity(self):
        self.assertEqual(self.summary["frozen_sha256"], self.signature)
        self.assertEqual(self.summary["policy"], self.policy.code)
        self.assertEqual(self.summary["input_files"], data.fingerprints(data.EXAM))
        self.assertEqual(self.summary["output_csv"],
                         {f.name: market.digest(f) for f in COURSE.glob("*.csv")})
        self.assertEqual(len(self.rows), 252)
        self.assertEqual(str(self.rows[0]["date"]), data.FIRST)
        self.assertEqual(str(self.rows[-1]["date"]), data.LAST)

    def test_rank_from_history_only(self):
        with tempfile.TemporaryDirectory() as name:
            work = Path(name)
            shutil.copyfile(HISTORY / "history_forecasts.csv", work / "history_forecasts.csv")
            winner, top, picks = selection.select(work, data.history())
            ranking = market.read_csv(work / "validation_ranking.csv")
            original = market.read_csv(HISTORY / "validation_ranking.csv")
            self.assertEqual(winner, self.policy)
            self.assertEqual(top["validation_rank"], 1)
            self.assertEqual(len(ranking), 375)
            self.assertEqual([r["code"] for r in original], [r["code"] for r in ranking])
            self.assertEqual([p["feature"] for p in picks], [p["feature"] for p in self.picks])

    def test_tampering_and_overwriting_are_blocked(self):
        with tempfile.TemporaryDirectory() as name:
            work = Path(name) / "copy"
            shutil.copytree(HISTORY, work)
            with self.assertRaises(FileExistsError):
                freeze.select(work, 1)
            with self.assertRaises(FileExistsError):
                replay.play(HISTORY, work, 1)
            ranking = work / "validation_ranking.csv"
            ranking.write_bytes(ranking.read_bytes() + b"\n")
            with self.assertRaises(ValueError):
                freeze.verify(work)
            shutil.copyfile(HISTORY / ranking.name, ranking)
            (work / "frozen.sha256").write_text("0"*64, encoding="ascii")
            with self.assertRaises(ValueError):
                freeze.verify(work)

    def test_batches_and_timezones(self):
        audit.clocks(self.rows, self.signals, self.fits, self.signature, self.policy)
        self.assertEqual([int(f["first_session"]) for f in self.fits], list(range(1, 253, 20)))
        us = [r["date"] for loc in (data.HISTORY, data.EXAM)
              for r in data.csv_rows(loc / "us.csv")]
        for i, s in enumerate(self.signals):
            day = s["target_date"]
            self.assertEqual(s["us_session"], max(x for x in us if x < day))
            self.assertEqual(s["decision_bjt"], day + " 09:00")
            self.assertEqual(s["fit_asof"], self.signals[i//20*20]["china_close_date"])
            self.assertLessEqual(s["max_label_date"], s["china_close_date"])
        self.assertEqual(self.signals[0]["us_session"], data.CUTOFF)
        bad = [*self.signals]
        bad[20] = dict(bad[20], fit_asof=bad[20]["target_date"])
        with self.assertRaises(ValueError):
            audit.clocks(self.rows, bad, self.fits, self.signature, self.policy)

    def test_stream_exposes_date_first(self):
        stream = StringIO("date,price\n2025-10-09,10\n2025-10-10,11\n2025-10-13,12\n")
        feed = replay.DailyFile(stream)
        self.assertEqual(stream.getvalue()[:stream.tell()], "date,price\n2025-10-09")
        rows = [{"date": "2025-10-08"}]
        feed.before("2025-10-10", rows)
        self.assertEqual(rows[-1], {"date": "2025-10-09", "price": "10"})
        self.assertEqual(stream.getvalue()[stream.tell():], ",11\n2025-10-13,12\n")
        broken = replay.DailyFile(StringIO("date,x\n2025-10-10,1\n2025-10-10,2\n"))
        with self.assertRaises(ValueError):
            broken.take()

    def test_replay_writes_before_both_domestic_quotes(self):
        real_take, real_fit = replay.DailyFile.take, learn.fit
        counts = {"index.csv": 0, "china.csv": 0}
        dates, batches = [s["target_date"] for s in self.signals], []
        with tempfile.TemporaryDirectory() as name:
            work = Path(name)

            def watch(feed):
                key = Path(feed.stream.name).name
                if key in counts:
                    n = counts[key]
                    self.assertEqual(feed.day, dates[n])
                    # 从另一句柄读，确保决定已实际写出，并且只写到该交易日。
                    with (work / "signals.csv").open(encoding="utf-8-sig") as log:
                        lines = log.readlines()
                    self.assertEqual(len(lines), n+2)
                    self.assertEqual(lines[-1].split(",")[0], feed.day)
                    counts[key] += 1
                else:
                    self.assertLess(feed.day, dates[counts["index.csv"]])
                return real_take(feed)

            def train(prices, past, pool, **kwargs):
                i = counts["index.csv"]
                self.assertEqual(counts["china.csv"], i)
                self.assertEqual(str(prices[-1]["date"]), dates[i-1] if i else data.CUTOFF)
                self.assertEqual(len(prices), len(past))
                self.assertEqual(kwargs["models"], (self.policy.model,))
                self.assertEqual(kwargs["paths"], self.policy.flows)
                batches.append(i)
                return real_fit(prices, past, pool, **kwargs)

            with patch.object(replay.DailyFile, "take", watch), patch.object(learn, "fit", train), \
                    redirect_stdout(StringIO()):
                daily, predictions, fits = replay.play(HISTORY, work, 1)
            self.assertEqual(counts, {"index.csv": 252, "china.csv": 252})
            self.assertEqual(batches, list(range(0, 252, 20)))
            audit.clocks(daily, predictions, fits, self.signature, self.policy)
            self.assertEqual(daily, self.rows)
            self.assertEqual([s["target"] for s in predictions], [int(s["target"]) for s in self.signals])
            for column in ("ridge", "gate", "utility", "shock", "etf_z"):
                np.testing.assert_allclose([s[column] for s in predictions],
                                           [float(s[column]) for s in self.signals],
                                           rtol=1e-8, atol=1e-9)

    def test_chinese_records_match_execution(self):
        with tempfile.TemporaryDirectory() as name:
            work = Path(name)
            for file in ("summary.json", "signals.csv", "daily.csv", "fits.csv", "orders.csv"):
                shutil.copyfile(COURSE / file, work / file)
            guide.export(work)
            for sheet in ("decisions_zh", "training_zh"):
                self.assertEqual(market.digest(work / "guide" / f"{sheet}.csv"),
                                 market.digest(COURSE / "guide" / f"{sheet}.csv"))
            days = table("guide/decisions_zh")
            self.assertEqual(len(days), 252)
            self.assertEqual([int(r["预测天数"]) for r in table("guide/training_zh")], [20]*12+[12])
            self.assertEqual([r["交易日期"] for r in days if r["模拟成交点位"]],
                             [r["date"] for r in table("orders")])
            self.assertEqual(days[-1]["实际操作"], "最后一天不新买")
            for r, s, mark in zip(days, self.signals, table("daily"), strict=True):
                self.assertEqual(r["交易日期"], s["target_date"])
                self.assertEqual(r["训练答案截止"], s["fit_asof"])
                self.assertEqual(r["收盘账户元"], format(float(mark["equity"]), ".2f"))

    def test_independent_decimal_account(self):
        prices = data.csv_rows(data.EXAM / "index.csv")
        initial = balance = high = Decimal(100000)
        fee, units, paid, dd = Decimal("0.0005"), Decimal(0), Decimal(0), Decimal(0)
        trades = []
        # 使用十进制金额逐日记账，不调用项目的收益或订单函数。
        for q, decision, mark in zip(prices, self.signals, table("daily"), strict=True):
            day, opening, close = q["date"], Decimal(q["open"]), Decimal(q["close"])
            self.assertEqual(day, decision["target_date"])
            self.assertEqual(day, mark["date"])
            if decision["target"] == "1" and not units and day != data.LAST:
                units, balance = balance / (opening * (1+fee)), Decimal(0)
                paid += units * opening * fee
                trades.append((day, "BUY"))
            elif units and decision["target"] == "0":
                self.assertLess(trades[-1][0], day)
                balance, paid = units * opening * (1-fee), paid + units * opening * fee
                units = Decimal(0)
                trades.append((day, "SELL"))
            if day == data.LAST and units:
                self.assertLess(trades[-1][0], day)
                balance, paid = units * close * (1-fee), paid + units * close * fee
                units = Decimal(0)
                trades.append((day, "SELL"))
            total = balance + units * close
            high = max(high, total)
            dd = max(dd, 1-total/high)
            self.assertAlmostEqual(float(total), float(mark["equity"]), places=6)
            self.assertAlmostEqual(float(1-total/high), float(mark["drawdown"]), places=10)
        self.assertEqual(trades, [(r["date"], r["side"]) for r in table("orders")])
        self.assertEqual(units, 0)
        course = self.summary["course"]
        self.assertAlmostEqual(float(balance), course["final_equity"], places=6)
        self.assertAlmostEqual(float(paid), course["fees_paid"], places=6)
        self.assertAlmostEqual(float(dd), course["max_drawdown"], places=10)
        self.assertAlmostEqual(float(balance/initial-1), course["net_return"], places=10)
        self.assertEqual(balance >= 3*initial, self.summary["reached_200"])
        for sheet in ("months", "trades"):
            compound = math.prod(1+float(r["net_return"]) for r in table(sheet))-1
            self.assertAlmostEqual(compound, course["net_return"], places=10)


if __name__ == "__main__":
    unittest.main()
