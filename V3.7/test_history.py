"""交易规则、时间边界、对照仓位及锁定结果。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from audit import annual_equal, audit_signals
from evaluate import account
from ledger import read
from sizing import NAMES, Engine, decide
from trial import source,same_budget
from walk import LIMITS, ROOT, Tape, checked, stream

OUT=ROOT/"outputs"


def case(**change):
    return dict(close_ret=0.,utility=.8,index=0.,sector=0.,rank=.5,etf_z=0.,gate=0.,volume63=0.,
                shock=0.,was_v3_long=1,control=-.001,calendar=.002,etf_open=.001,
                blend_open=.001,sigma20=.01,sigma126=.02) | change


class Sizing(TestCase):
    def test_active_exit_only(self):
        self.assertEqual(decide(case(),"v36"),.5)
        self.assertEqual(decide(case(),"stable"),.75)
        self.assertEqual(decide(case(sigma20=.02),"stable"),.75)
        self.assertEqual(decide(case(sigma20=.021),"stable"),.5)
        self.assertEqual(decide(case(calendar=.001),"stable"),0.)
        self.assertEqual(decide(case(was_v3_long=0),"stable"),0.)
        self.assertEqual(decide(case(rank=.76),"stable"),1.)

    def test_no_veto_override(self):
        for key,val in (("gate",-.003),("volume63",-1.51),("shock",1.51)):
            for ix in (0.,-.02):
                r=case(index=ix,control=.1,calendar=.1,**{key:val})
                self.assertEqual({decide(r,k) for k in NAMES},{0.})

    def test_budget_in_each_year(self):
        yr=np.array([1,1,1,1,2,2,2,2])
        v=np.array([1.,0.,1.,0.,1.,0.,1.,0.])
        p=np.array([1.,.5,1.,.5,1.,.5,1.,.5])
        w=np.array([1.,.75,1.,.5,1.,.75,1.,.75])
        u=annual_equal(yr,v,p,w)
        self.assertEqual(u[1],.625)
        self.assertEqual(u[7],.75)
        for y in np.unique(yr):
            self.assertEqual(u[yr==y].sum(),w[yr==y].sum())
        a,b=same_budget(v,p,w)
        self.assertAlmostEqual(a.sum(),b.sum())
        self.assertEqual(a[1],.6875)
        self.assertTrue(np.array_equal(b,w))

    def test_cost_and_terminal_sale(self):
        bars=[dict(date=str(i),open=op,close=cl) for i,(op,cl) in enumerate(((10,11),(11,11),(12,13)))]
        stats,curve,orders=account(bars,[1.,.75,1.])
        self.assertEqual([o["side"] for o in orders],["BUY","SELL","SELL"])
        self.assertEqual(orders[-1]["time"],"15:00")
        self.assertAlmostEqual(curve[1]["weight"],.75)
        self.assertEqual(curve[-1]["units"],0.)
        self.assertAlmostEqual(stats["fees"],sum(o["fee"] for o in orders))
        self.assertEqual(account(bars,[0.,0.,1.])[0]["net_return"],0.)


class Causality(TestCase):
    def test_registered_end_dates(self):
        with self.assertRaises(ValueError):
            checked("other")
        count=0
        for part,(_,end,last_us,n) in LIMITS.items():
            files=checked(part)
            count+=len(files)
            for kind,f in files.items():
                dates=[r["date"] for r in read(f)]
                self.assertEqual(sorted(set(dates)),dates)
                self.assertEqual(dates[-1],last_us if kind in ("world","us") else end)
            self.assertEqual(len(read(OUT/part/"signals.csv")),n)
            self.assertEqual(read(OUT/part/"daily.csv")[-1]["next_open"],"")
        self.assertEqual(count,19)

    def test_training_end(self):
        all_rows=[]
        fits=[]
        for k in LIMITS:
            all_rows+=read(OUT/k/"signals.csv")
            fits+=read(OUT/k/"increment_fits.csv")
            for f in read(OUT/k/"screens.csv"):
                self.assertLess(f["last_input"][:4],f["first_target"][:4])
        self.assertEqual([f["first_prediction"] for f in fits],[r["date"] for r in all_rows[::20]])
        for i,f in enumerate(fits):
            self.assertTrue(f["last_signal"]<f["label_end"]<f["first_prediction"])
            if i:
                self.assertEqual(f["last_signal"],all_rows[i*20-2]["date"])
                self.assertEqual(f["label_end"],all_rows[i*20-1]["date"])

    def test_shock_is_visible_only_tomorrow(self):
        original=Tape.take
        def replace(tape):
            row=original(tape)
            if row["date"]=="2022-12-29" and "amount" in row and "open" in row:
                for name in ("open","close","low","high","amount"):
                    row[name]=str(float(row[name])*1.05)
            return row
        with TemporaryDirectory() as tmp,patch.object(Tape,"take",replace):
            history=stream(Path(tmp),{"early":NAMES},decide,engine=Engine())
            next(history)
            history.close()
            changed=read(Path(tmp)/"early/signals.csv")
        old=read(OUT/"early/signals.csv")
        self.assertEqual(changed[-2]["date"],"2022-12-29")
        for a,b in zip(changed[:-1],old[:-1],strict=True):
            for k in ("p_score","sigma20","sigma126","stable_target","v36_target","v3_target"):
                self.assertAlmostEqual(float(a[k]),float(b[k]),places=9)
        for k in ("sigma20","sigma126","prev_close"):
            self.assertNotEqual(changed[-1][k],old[-1][k])

    def test_frozen_and_reference(self):
        for file in ("early_lock.json","frozen.json"):
            self.assertEqual((ROOT/file).read_bytes(),(OUT/file).read_bytes())
            self.assertEqual(source(),json.loads((ROOT/file).read_text("utf-8"))["source"])
        audit_signals(OUT)
        self.assertEqual(json.loads((ROOT/"frozen.json").read_text("utf-8"))["rule"],"stable")
        self.assertEqual(len(read(ROOT/"evidence/transfer.csv")),24)

