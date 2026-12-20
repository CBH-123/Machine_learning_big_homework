"""独立于历史选参的时间、仓位、账本和隔离测试。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from unittest.mock import patch

from audit import binary, read, episodes
from evaluate import account
from policy import BASE, CURRENT, PREVIOUS, candidate, decide
from run import record, verdict
from strategy import Strategy, allow
import walk

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"outputs"


class Boundaries(unittest.TestCase):
    def test_registered_inputs(self):
        self.assertEqual(list(walk.LIMITS), ["early","year23","year24","year25"])
        self.assertEqual(walk.LIMITS["year25"][1:3],("2025-10-09","2025-10-08"))
        last = {}
        count = 0
        for part, (_, end, us_end, _) in walk.LIMITS.items():
            files = walk.checked(part)
            self.assertEqual(set(files),{"index","us","world","china"} | ({"tcn"} if part!="year25" else set()))
            for key,path in files.items():
                rows = read(path)
                dates = [r["date"] for r in rows]
                self.assertGreater(dates[0],last.get(key,""))
                self.assertEqual(dates, sorted(set(dates)))
                self.assertEqual(dates[-1],us_end if key in ("us","world") else end)
                last[key] = dates[-1]
                if key=="tcn":
                    self.assertTrue(all(x["trained_through"]<x["date"] for x in rows))
                    count += len(rows)
        self.assertEqual(count,1699)
        with self.assertRaises(ValueError):
            walk.checked("unregistered")

    def test_labels_quotes_and_selection(self):
        for part, (first,last,_,n) in walk.LIMITS.items():
            rows = read(OUT/part/"signals.csv")
            self.assertEqual((rows[0]["date"],rows[-1]["date"],len(rows)),(first,last,n))
            for r in rows:
                self.assertLessEqual(r["trained_through"], r["last_cn"])
                self.assertLess(r["last_cn"],r["date"])
                self.assertLess(r["us_session"],r["date"])
                self.assertLess(r["assumed_us_bjt"], r["decision_bjt"])
                self.assertFalse(any(k in r for k in ("open","close","next_open")))
            for r in read(OUT/part/"fits.csv"):
                self.assertLess(r["trained_through"],r["first_prediction"])
                self.assertEqual(r["open_label_end"],r["trained_through"])
                self.assertEqual(r["close_label_end"],r["trained_through"])
                self.assertLess(r["open_last_signal"],r["open_label_end"])
            for r in read(OUT/part/"screens.csv"):
                self.assertLess(r["last_input"][:4],r["first_target"][:4])
        for r in read(OUT/"annual_checks.csv"):
            self.assertEqual(int(r["last_input"][:4])+1,int(r["first_target"][:4]))
            self.assertEqual(int(r["first_input"][:4])+3,int(r["first_target"][:4]))

    def test_same_day_is_hidden(self):
        # 最后一天替换指数和辅助境内价格。记录取价一刻看到的信号，不能影响当日交易。
        baseline = read(OUT/"year24/signals.csv")[-1]
        last = baseline["date"]
        old = walk.Tape.take
        calls = []
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            def altered(tape):
                key = Path(tape.stream.name).stem
                if tape.day==last and key in ("index","china"):
                    observed = read(folder/"year24/signals.csv")[-1]
                    self.assertEqual(observed["date"],last)
                    calls.append(key)
                    item = old(tape)
                    for col in item:
                        if col!="date" and item[col]:
                            item[col] = str(1.5 * float(item[col]))
                    return item
                return old(tape)

            plans = {"early":(BASE,), "year23":(BASE,PREVIOUS,CURRENT), "year24":(BASE,PREVIOUS,CURRENT)}
            with patch.object(walk.Tape,"take",altered):
                _, decisions, bars = list(walk.stream(folder,plans,decide,through="year24",engine=Strategy()))[-1]
            self.assertEqual(calls,["index","china"])
            self.assertNotEqual(bars[-1]["open"],float(read(OUT/"development_run/daily.csv")[-1]["open"]))
            for key in ("foreign_open","blend_open","gate","v3_target","v34_target"):
                self.assertAlmostEqual(float(baseline[key]),decisions[-1][key],places=9)

    def test_lock_and_recommendation(self):
        data = read(OUT/"year23/signals.csv")+read(OUT/"year24/signals.csv")
        self.assertEqual((OUT/"frozen.json").read_bytes(),(ROOT/"development_lock.json").read_bytes())
        lock = json.loads((OUT/"frozen.json").read_text("utf8"))
        self.assertFalse(any("year25" in line for line in lock["inputs"]))
        self.assertEqual(lock,record(data))
        metrics = {x["strategy"]:{k:float(x[k]) for k in ("net","stress_net","high_slip_net","dd","stress_dd")}
                   for x in read(OUT/"year25/metrics.csv")}
        proof = json.loads((OUT/"year25/paired.json").read_text("utf8"))
        self.assertEqual(verdict(metrics,proof),json.loads((OUT/"decision.json").read_text("utf8")))


class Trading(unittest.TestCase):
    def test_no_addition_after_veto_or_extension(self):
        row = dict(close_ret=0.,utility=.7,index=-.005,sector=0.,rank=.5,etf_z=0.,
                   gate=.001,volume63=0.,shock=0.,foreign_open=.0006,blend_open=.001,
                   was_v3_long=1,allowed=1)
        self.assertTrue(candidate(row))
        self.assertEqual(decide(row,BASE),0.)
        self.assertEqual(decide(row,CURRENT),1.)
        for flag in (dict(volume63=-1.6),dict(gate=-.003),dict(shock=1.51),dict(allowed=0),
                     dict(was_v3_long=0),dict(index=0),dict(foreign_open=.0005),dict(blend_open=0)):
            self.assertEqual(decide(row|flag,CURRENT),0.)
        self.assertEqual(decide(row|dict(rank=.76,was_v3_long=0,allowed=0),CURRENT),1.)

    def test_annual_admission_can_disable(self):
        history = [dict(first=f"{y}-01-03",last=f"{y}-12-30",changes=4,
                        log_gain=.02,best_day=.01) for y in range(2020,2023)]
        self.assertEqual(allow("2023-01-03",history)["allowed"],1)
        for change in (dict(best_day=.07),dict(changes=3)):
            bad = [history[0]|change, *history[1:]]
            self.assertEqual(allow("2023-01-03",bad)["allowed"],0)
        self.assertEqual(allow("2023-01-03",[history[0],history[1]|dict(log_gain=-.001),
                                             history[2]|dict(log_gain=-.001)])["allowed"],0)
        with self.assertRaises(ValueError):
            allow("2022-01-03",history)

    def test_exit_dates_and_attribution(self):
        days = read(OUT/"comparable/daily.csv")
        self.assertEqual(len(days),668)
        self.assertEqual(len(episodes(days)),16)
        for part in ("year23","year24","year25"):
            prior = 0
            for r in read(OUT/part/"signals.csv"):
                self.assertEqual(int(r["was_v3_long"]),prior)
                prior = int(float(r["v3_target"]))
                if r["v3_target"]!=r["v34_target"]:
                    self.assertEqual((r["local_stop"],r["world_stop"],r["was_v3_long"]),("0","0","1"))
                    self.assertEqual((r["v3_target"],r["v34_target"]),("0.0","1.0"))
        for key in ("v3","v34"):
            net,_ = binary(days,key,0.)
            self.assertAlmostEqual(net,float(days[-1][key+"_equity"])/100000-1,places=10)

    def test_final_day(self):
        bars = [dict(date=f"2022-02-0{i}", open=100., close=115.) for i in (7,8)]
        _, values, orders = account(bars,[0.,1.])
        self.assertFalse(orders)
        self.assertEqual(values[-1]["equity"],100000.)
        _, values, orders = account(bars,[1.,1.])
        self.assertEqual([x["side"] for x in orders],["BUY","SELL"])
        self.assertEqual(orders[-1]["time"],"15:00")
        self.assertEqual(values[-1]["units"],0.)


if __name__=="__main__":
    unittest.main()

