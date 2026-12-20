"""从 V3.1 目录执行 python -B -m unittest discover -s tests -v。"""
import csv
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import model
from evaluate import account
from walk import ARMS, ROOT, Tape, decide, save, stream


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


class StrategyTests(unittest.TestCase):
    def setUp(self):
        self.row = dict(rank=.8, sector=0., index=0., volume63=0., gate=.01,
                        utility=.8, close_ret=.002, open_ret=-.001, etf_z=0.)

    def test_half_or_full(self):
        d = decide(self.row)
        self.assertEqual([d[k+"_target"] for k in ARMS], [1., .5, .5])
        self.assertEqual(decide(dict(self.row, open_ret=0))["open_target"], .5)

    def test_entry_independent_of_size(self):
        d = decide(dict(self.row, rank=.5))
        self.assertEqual([d[k+"_target"] for k in ARMS], [1., .5, 0.])
        d = decide(dict(self.row, rank=.5, close_ret=0., open_ret=.002))
        self.assertEqual([d[k+"_target"] for k in ARMS], [0., 0., 1.])

    def test_veto(self):
        for change in (dict(volume63=-2), dict(gate=-.003)):
            d = decide(dict(self.row, **change))
            self.assertTrue(all(d[k+"_target"] == 0 for k in ARMS))

    def test_samples_are_mature(self):
        n = model.N + 30
        rows = [[i+2, 0, 0, (i+3)**2] for i in range(n)]
        p = SimpleNamespace(days=list(range(n)), cn=rows, vectors=[{"x":i} for i in range(n)])
        x, y, v, op = model.samples(p)
        np.testing.assert_array_equal(x, np.arange(n-model.N,n))
        self.assertEqual([r["x"] for r in v], list(range(n-model.N-1,n-1)))
        for j, r in enumerate(v):
            k = r["x"]
            self.assertAlmostEqual(op[j], rows[k+1][0]/rows[k][0]-1)
            self.assertAlmostEqual(y[j], rows[k+1][3]/rows[k][3]-1)

    def test_same_day_rejected(self):
        with self.assertRaises(ValueError):
            model.fit(SimpleNamespace(days=["2025-10-10"]), "2025-10-10")
        with self.assertRaises(ValueError):
            model.History().before("2025-10-10", {"date":"2025-10-10"})

    def test_partial_rebalance_and_terminal(self):
        bars = [dict(date=str(i), open=10+i, close=11+i) for i in range(5)]
        m, curve, orders = account(bars, [.5, .5, 1., .5, 1.], .001)
        self.assertEqual([o["date"] for o in orders], ["0","2","3","4"])
        self.assertAlmostEqual(curve[0]["weight"], .5)
        self.assertGreater(curve[1]["weight"], .5)
        self.assertAlmostEqual(curve[2]["weight"], 1.)
        self.assertAlmostEqual(curve[3]["weight"], .5)
        self.assertEqual(orders[-1]["time"], "15:00")
        self.assertEqual(curve[-1]["units"], 0.)
        self.assertEqual(account(bars,[0,0,0,0,1])[0]["final_equity"], 100000.)
        self.assertGreater(m["fees"], 0)

    def test_flat_round_trip_cost(self):
        b = [dict(date=str(i), open=20., close=20.) for i in range(2)]
        m, _, _ = account(b,[1.,0.])
        self.assertAlmostEqual(m["final_equity"], 100000*(1-.0005)/(1+.0005))


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_history_in_isolation(self):
        shutil.copytree(ROOT/"data/history", self.root/"data/history")
        (_, signals, _), = stream(self.root/"data", self.root/"out", True)
        self.assertEqual(len(signals),668)
        self.assertEqual(signals[-1]["date"],"2025-10-09")

    def test_decisions_before_all_domestic_reads(self):
        # 验证和考核两段的每一天，读取指数、境内辅助日线前，指令均已写入。
        original = Tape.take
        counts = {"index":0, "china":0}
        latest = {}
        def checked(feed):
            path = Path(feed.stream.name)
            if path.stem in counts and feed.day >= "2023-01-01":
                part = "exam" if path.parent.name=="exam" else "validation"
                sink = self.root/part/"signals.csv"
                if part not in latest:
                    f = sink.open(encoding="utf-8-sig", newline="")
                    self.addCleanup(f.close)
                    latest[part] = [csv.DictReader(f), None]
                reader, row = latest[part]
                if path.stem=="index":
                    row = next(reader)
                    latest[part][1] = row
                self.assertEqual(row["date"],feed.day)
                self.assertTrue(row["trained_through"] <= row["last_cn"] < feed.day)
                self.assertLess(row["assumed_us_bjt"],row["decision_bjt"])
                self.assertNotIn("open",row)
                self.assertTrue(all(row[k+"_target"] in ("0.0","0.5","1.0") for k in ARMS))
                counts[path.stem] += 1
            return original(feed)
        with patch.object(Tape,"take",checked):
            list(stream(ROOT/"data",self.root))
        self.assertEqual(counts,{"index":920,"china":920})

    def test_retraining_day_with_future_removed(self):
        # 物理截断在第 21 天，改变当日国内全部字段。允许程序拒绝结算。
        shutil.copytree(ROOT/"data/history", self.root/"data/history")
        exam = self.root/"data/exam"
        exam.mkdir()
        n = 21
        date = read(ROOT/"data/exam/index.csv")[n-1]["date"]
        for name in ("index.csv","china.csv","us.csv"):
            rows = read(ROOT/"data/exam"/name)
            prefix = [r for r in rows if r["date"]<date]
            if name!="us.csv":
                prefix.append({k: date if k=="date" else str(float(v)*1.75) for k,v in prefix[-1].items()})
            save(exam/name,prefix)
        with self.assertRaisesRegex(ValueError,"exam 行情长度"):
            list(stream(self.root/"data",self.root/"out"))
        actual = read(self.root/"out/exam/signals.csv")
        ref = read(ROOT/"outputs/exam/signals.csv")
        self.assertEqual(len(actual), n)
        for a,b in zip(actual,ref[:n],strict=True):
            for k in a:
                if a[k] != b[k]:
                    self.assertAlmostEqual(float(a[k]),float(b[k]),delta=1e-8)

    def test_boundary_label_not_scored(self):
        for stage in ("exam","validation"):
            rows = read(ROOT/"outputs"/stage/"evaluation.csv")
            self.assertTrue(all(r["next_date"] == q["date"] for r,q in zip(rows,rows[1:])))
            self.assertFalse(rows[-1]["next_open"])
            self.assertFalse(rows[-1]["actual_open_ret"])

