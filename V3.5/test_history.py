"""V3.5 复现及时间约束。测试不会更改随包输入或输出。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from audit import read, simulate
from evaluate import account
from guard import Guard, cap, review
from policy import BASE, CURRENT, action, decide
from run import source
import walk

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"outputs"


class History(unittest.TestCase):
    def test_inputs_and_cutoffs(self):
        self.assertEqual(list(walk.LIMITS),["early","year23","year24","year25"])
        end = walk.LIMITS["year25"]
        self.assertEqual(end[1:3],("2025-10-09","2025-10-08"))
        last = {}
        n = 0
        for part,(_,cn,us,_) in walk.LIMITS.items():
            paths = walk.checked(part)
            self.assertEqual(set(paths),{"index","us","china","world"}|({"tcn"} if part!="year25" else set()))
            for name,file in paths.items():
                records = read(file)
                dates = [x["date"] for x in records]
                self.assertEqual(dates,sorted(set(dates)))
                self.assertGreater(dates[0],last.get(name,""))
                self.assertEqual(dates[-1],us if name in ("world","us") else cn)
                last[name] = dates[-1]
                if name=="tcn":
                    n += len(dates)
                    self.assertTrue(all(r["trained_through"]<r["date"] for r in records))
        self.assertEqual(n,1699)
        with self.assertRaises(ValueError):
            walk.checked("unregistered")

    def test_damaged_input_refused(self):
        import shutil
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            shutil.copyfile(ROOT/"inputs.sha256",folder/"inputs.sha256")
            (folder/"data/early").mkdir(parents=True)
            (folder/"data/early/index.csv").write_text("unexpected",encoding="ascii")
            with patch.object(walk,"ROOT",folder), self.assertRaisesRegex(ValueError,"输入已改变"):
                walk.checked("early")

    def test_causal_signals(self):
        prev=0
        past=[]
        for name,(first,last,_,n) in walk.LIMITS.items():
            path=OUT/name
            data=read(path/"signals.csv")
            self.assertEqual((data[0]["date"],data[-1]["date"],len(data)),(first,last,n))
            for row in data:
                self.assertLessEqual(row["trained_through"],row["last_cn"])
                self.assertLessEqual(row["entry_through"],row["last_cn"])
                self.assertLess(row["last_cn"],row["date"])
                self.assertLess(row["us_session"],row["date"])
                self.assertLess(row["assumed_us_bjt"],row["decision_bjt"])
                self.assertFalse(any(k in row for k in ("open","close","next_open")))
                self.assertEqual(int(row["prior_base"]),prev)
                self.assertEqual(int(row["mean_n"]),len(past[-126:]))
                expected = float(np.mean(past[-126:])) if len(past)>=20 else 0.
                self.assertAlmostEqual(float(row["foreign_mean"]),expected,places=12)
                past.append(float(row["foreign_open"]))
                prev=int(float(row["v3_target"]))
            for r in read(path/"entry_fits.csv"):
                self.assertLess(r["last_signal"],r["label_end"])
                self.assertLess(r["label_end"],r["first_prediction"])
                self.assertEqual(sum(int(r[k]) for k in ("bull","bear","sideways")),int(r["n"]))
            for r in read(path/"fits.csv"):
                self.assertLess(r["open_last_signal"],r["open_label_end"])
                self.assertLess(r["open_label_end"],r["first_prediction"])
                self.assertLess(r["close_label_end"],r["first_prediction"])
            for r in read(path/"screens.csv"):
                self.assertLess(r["last_input"][:4],r["first_target"][:4])
        for r in read(OUT/"annual_checks.csv"):
            self.assertLess(r["last_input"][:4],r["first_target"][:4])
            self.assertTrue(all(x<=r["last_input"] for x in r["removed"].split("|")))

    def test_current_day_invisible(self):
        # 放大末日原始境内行情，核对盘前预测和仓位不受影响。
        last=read(OUT/"year23/signals.csv")[-1]
        calls=[]
        old=walk.Tape.take
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            def change(tape):
                key=Path(tape.stream.name).stem
                if tape.day==last["date"] and key in ("china","index"):
                    self.assertEqual(read(folder/"year23/signals.csv")[-1]["date"],tape.day)
                    calls.append(key)
                    item=old(tape)
                    for k in item:
                        if k!="date" and item[k]:
                            item[k]=str(1.5*float(item[k]))
                    return item
                return old(tape)
            plan={"early":(BASE,), "year23":(BASE,CURRENT)}
            with patch.object(walk.Tape,"take",change):
                _,rows,bars=list(walk.stream(folder,plan,decide,through="year23",engine=Guard()))[-1]
            self.assertEqual(calls,["index","china"])
            self.assertNotEqual(bars[-1]["open"],float(read(OUT/"year23/daily.csv")[-1]["open"]))
            for k in ("macro_global","foreign_open","blend_open","v3_target","v35_target","state"):
                self.assertAlmostEqual(float(last[k]),rows[-1][k],places=9)

    def test_lock(self):
        p=ROOT/"development_lock.json"
        self.assertEqual(p.read_bytes(),(OUT/"frozen.json").read_bytes())
        frozen=json.loads(p.read_text("utf-8"))
        self.assertEqual(frozen["source"],source())
        self.assertEqual(frozen["development_end"],"2022-12-30")
        self.assertEqual(frozen["proposed"],[[x["date"],float(x["proposed_change"])]
                         for x in read(OUT/"early/signals.csv") if float(x["proposed_change"])])


class Rules(unittest.TestCase):
    def test_limits(self):
        self.assertEqual(cap(11,3,3,.1,.05,.05),0.)
        self.assertEqual(cap(12,1,3,.1,.05,.05),0.)
        self.assertEqual(cap(25,3,3,0.,.05,.05),0.)
        self.assertEqual(cap(25,2,4,.1,.05,.05),.25)
        self.assertEqual(cap(25,3,4,.1,-.01,.1),.25)
        self.assertEqual(cap(25,3,4,.1,.05,-.1),.25)
        self.assertEqual(cap(25,3,4,.1,.05,.05),.5)
        with self.assertRaises(ValueError):
            review("2024-01-02",[{"last":"2024-12-31"}]*3)

    def test_proposals(self):
        r=dict(prior_base=0, gate=0., volume63=0.,shock=0.,state=1, close_ret=0.,
               index=0., sector=0.,rank=.5, etf_z=0., macro_global=-.001, blend_open=.0005,
               foreign_open=.002,foreign_mean=.0003,screen_limit=.5,extra_limit=.5)
        self.assertEqual(action(r),("extra",.5))
        self.assertEqual(decide(r|dict(foreign_open=.0006),CURRENT),.25)
        self.assertEqual(decide(r|dict(extra_limit=0.),CURRENT),0.)
        self.assertEqual(decide(r|dict(state=0),CURRENT),0.)
        first=r|dict(rank=.8)
        self.assertEqual(action(first),("screen",-.5))
        self.assertEqual(decide(first|dict(screen_limit=.25),CURRENT),.75)
        self.assertEqual(decide(first|dict(prior_base=1),CURRENT),1.)
        self.assertEqual(decide(r|dict(prior_base=1),CURRENT),0.)
        for stop in (dict(shock=1.51),dict(gate=-.003),dict(volume63=-1.51)):
            for case in (first,r):
                self.assertEqual(decide(case|stop,CURRENT),0.)

    def test_no_veto_override_or_exit_change(self):
        for part in ("year23","year24","year25"):
            for row in read(OUT/part/"signals.csv"):
                v3,v35=map(float,[row["v3_target"],row["v35_target"]])
                self.assertLessEqual(abs(v35-v3),.5)
                if int(row["prior_base"]) or int(row["local_stop"]) or int(row["world_stop"]):
                    self.assertEqual(v3,v35)
                if v35>v3:
                    self.assertEqual(row["state"],"1")

    def test_independent_cost_account(self):
        rng=np.random.default_rng(35)
        # 合成测试，覆盖半仓漂移、止损、末日清算和不同滑点。
        n=36
        bars=[dict(date=f"t{i:03}",open=a,close=b) for i,(a,b) in enumerate(rng.uniform(80,120,(n,2)))]
        weights=rng.choice([0.,.25,.5,.75,1.],size=(25,n))
        for slip in (0.,.0005,.001):
            net,dd,marks=simulate(bars,weights,slip,True)
            for i,w in enumerate(weights):
                metrics,curve,orders=account(bars,w.tolist(),slip)
                self.assertAlmostEqual(net[i],metrics["net_return"],places=10)
                self.assertAlmostEqual(dd[i],metrics["max_drawdown"],places=10)
                np.testing.assert_allclose(marks[:,i],[r["equity"] for r in curve],rtol=1e-10)
                self.assertTrue(all(o["side"]!="BUY" or o["date"]!=bars[-1]["date"] for o in orders))
                self.assertAlmostEqual(curve[-1]["units"],0.)


if __name__=="__main__":
    unittest.main()

