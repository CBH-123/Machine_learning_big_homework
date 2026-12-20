"""历史数据边界、交易和滚动决策测试。"""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from combine import adaptive, load_panel, train, EXPERTS
from evaluate import account
from friction import transition
from strategy import REFERENCE, decide, nominate
from walk import ROOT, checked_files, LIMITS, stream, Tape
from verify import read, reconcile


class HistoricalTests(unittest.TestCase):
    def test_whitelist(self):
        self.assertEqual(set(LIMITS),{"development","confirmation"})
        with self.assertRaises(ValueError):
            checked_files("exam")
        for section,(_,end,us_end,_) in LIMITS.items():
            for name,file in checked_files(section).items():
                d=[x["date"] for x in read(file)]
                self.assertEqual(d,sorted(set(d)))
                self.assertEqual(d[-1],us_end if name=="us" else end)
                self.assertLessEqual(max(d),"2025-10-09")

    def test_fit_dates(self):
        days=[]
        for stage in LIMITS:
            days.extend(r["date"] for r in read(ROOT/"data"/stage/"index.csv"))
            for fit in read(ROOT/"outputs"/stage/"fits.csv"):
                t=days.index(fit["first_prediction"])
                self.assertEqual(fit["open_last_signal"],days[t-2])
                self.assertEqual(fit["open_label_end"],days[t-1])
                self.assertEqual(fit["close_last_signal"],days[t-1])
                self.assertEqual(fit["close_label_end"],days[t-1])

    def test_already_written(self):
        """两张境内表在逐日读取价格时，已有相应日期的盘前信号。"""
        counts={"index":0,"china":0}
        original=Tape.take
        with TemporaryDirectory() as tmp:
            handles,reader,latest={},{},{}
            def checked(feed):
                file=Path(feed.stream.name)
                section=file.parent.name
                if file.stem in counts and feed.day>="2021-01-01":
                    if section not in handles:
                        f=(Path(tmp)/section/"signals.csv").open(encoding="utf-8-sig",newline="")
                        handles[section]=f
                        reader[section]=csv.DictReader(f)
                    if file.stem=="index":
                        latest[section]=next(reader[section])
                    r=latest[section]
                    self.assertEqual(feed.day,r["date"])
                    self.assertTrue(r["trained_through"]<=r["last_cn"]<r["date"])
                    self.assertTrue(r["assumed_us_bjt"]<r["decision_bjt"])
                    self.assertNotIn("open",r)
                    counts[file.stem]+=1
                return original(feed)
            try:
                with patch.object(Tape,"take",checked):
                    list(stream(Path(tmp),dict.fromkeys(LIMITS,EXPERTS),decide,confirm=True))
            finally:
                for f in handles.values():
                    f.close()
        self.assertEqual(counts,{"index":1153,"china":1153})

    def test_confirmation_excluded_from_nomination(self):
        rows=read(ROOT/"outputs/development/metrics.csv")
        for r in rows:
            for k in ("days","stress_net","stress_dd"):
                r[k]=float(r[k])
        changed=rows+[dict(period="2024",strategy=REFERENCE,stress_net=12345)]
        self.assertEqual(nominate(rows),nominate(changed))

    def test_latest_unfinished_interval_excluded(self):
        r=[{"group":"x"},{"group":"y"},{"group":"z"}]
        result=train(r,[100.,101.,102.],["a","b","c"])
        self.assertEqual(set(result),{"x","y"})
        self.assertAlmostEqual(result["y"][1],(102./101.-1)/21)

    def test_rolling_masked(self):
        # 在第 21 个滚动组合交易日截断并篡改当日价格，比较全部已写出的指令。
        rows,bars=load_panel(ROOT/"outputs")
        n=next(i for i,x in enumerate(rows) if x["date"]>="2023-01-01")+21
        bars[n-1].update(open=1.,close=2.)
        with TemporaryDirectory() as d:
            out=Path(d)/"decisions.csv"
            adaptive(rows[:n],bars[:n],out)
            self.assertEqual(read(out),read(ROOT/"outputs/rolling/decisions.csv")[:21])

    def test_fees_and_no_terminal_purchase(self):
        bars=[dict(date=str(i),open=10.,close=10.) for i in range(4)]
        m,_,orders=account(bars,[.5,1.,0.,1.])
        self.assertEqual(len(orders),3)
        self.assertAlmostEqual(m["final_equity"],100000*(1-.0005)/(1+.0005))
        self.assertEqual(transition(1.,0.,0.),0.)
        self.assertEqual(transition(0.,.5,0.),.5)
        self.assertEqual(transition(.5,1.,.0002),.5)

    def test_ledger(self):
        for name in ("development","confirmation","rolling","cost"):
            self.assertGreater(reconcile(ROOT/"outputs"/name),0)


if __name__=="__main__":
    unittest.main()

