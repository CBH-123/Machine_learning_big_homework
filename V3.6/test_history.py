"""预测时点、锁定记录、信号对照与交易约束的回归测试。"""
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import walk
from audit import read, verify_inputs
from evaluate import account
from final import CalendarModel, NAMES, decide, targets, sources, selection
from increment import GROUPS, PartialModel, calendar_fields
from walk import ROOT, Tape, LIMITS

OUT = ROOT/"outputs"


def record(**fields):
    return dict(close_ret=0., utility=.8, index=0., sector=0., rank=.5, etf_z=0.,
                gate=0., volume63=0., shock=0., was_v3_long=1, control=-.001, calendar=.002) | fields


class Decision(TestCase):
    def test_score_is_incremental(self):
        self.assertEqual(targets(record()),dict(v3=0.,always=.5,control=0.,v36=.5))
        self.assertEqual(decide(record(control=.001,calendar=-.001),"v36"),0.)
        self.assertEqual(decide(record(control=.001,calendar=-.002),"control"),.5)
        self.assertEqual(decide(record(was_v3_long=0),"v36"),0.)
        self.assertEqual(decide(record(close_ret=.002,calendar=-.5),"v36"),1.)

    def test_all_vetoes_are_preserved(self):
        for field,val in (("gate",-.003),("volume63",-1.6),("shock",1.51)):
            for x in (-.02,0.):
                r=record(index=x,calendar=1.,control=1.,**{field:val})
                self.assertEqual(set(targets(r).values()),{0.})

    def test_control_copy_adds_nothing(self):
        rng=np.random.default_rng(41)
        x = rng.normal(size=(320,4))
        y = .01*x[:,0]+rng.normal(size=320)*.0001
        groups = {k:x.copy() for k in GROUPS}
        model = PartialModel(x,groups,y)
        extra = model.predict(x[0],{k:x[0] for k in GROUPS})
        self.assertLess(model.max_overlap,1e-10)
        for k in GROUPS:
            self.assertAlmostEqual(extra[k],0.,places=12)

    def test_accrual_and_last_day(self):
        bars = [dict(date=str(i),open=op,close=cl) for i,(op,cl) in enumerate(((10,10),(11,12),(11,14)))]
        m,curve,orders=account(bars,[1.,.5,1.])
        self.assertEqual([o["side"] for o in orders],["BUY","SELL","SELL"])
        self.assertEqual(orders[-1]["time"],"15:00")
        self.assertAlmostEqual(curve[1]["weight"],.5)
        self.assertEqual(curve[-1]["units"],0.)
        self.assertAlmostEqual(sum(o["fee"] for o in orders),m["fees"])
        self.assertEqual(account(bars,[0.,0.,1.])[0]["net_return"],0.)
        for invalid in (-1.,1.5):
            with self.assertRaises(ValueError):
                account(bars,[0.,invalid,0.])


class Timeline(TestCase):
    def test_us_cutoff_and_calendar(self):
        tape=Tape(io.StringIO("date,q\n2020-02-27,1\n2020-02-28,2\n"))
        self.assertEqual(tape.before("2020-02-28")["q"],"1")
        self.assertEqual(tape.before("2020-03-02")["q"],"2")
        z=calendar_fields("2020-03-02","2020-02-28","2020-02-28")
        self.assertEqual(z[0],1.)
        self.assertEqual(z[7],1.)
        self.assertEqual(z[-2],0.)
        self.assertEqual(z[-1],1.)

    def test_file_whitelist_and_dates(self):
        with self.assertRaises(ValueError):
            walk.checked("unknown")
        for k,(first,last,us_end,n) in LIMITS.items():
            files=walk.checked(k)
            self.assertEqual(len(files),4 if k=="year25" else 5)
            for kind,f in files.items():
                days = [r["date"] for r in read(f)]
                self.assertEqual(days,sorted(set(days)))
                self.assertEqual(days[-1],us_end if kind in ("us","world") else last)
            rows=read(OUT/k/"signals.csv")
            self.assertEqual((rows[0]["date"],rows[-1]["date"],len(rows)),(first,last,n))
            for r in read(OUT/k/"increment_fits.csv"):
                self.assertTrue(r["last_signal"]<r["label_end"]<r["first_prediction"])
                self.assertLessEqual(int(r["n"]),1260)
                self.assertLess(float(r["max_abs_cross_moment"]),1e-7)
            for r in read(OUT/k/"screens.csv"):
                self.assertLess(r["last_input"][:4],r["first_target"][:4])
            self.assertEqual(read(OUT/k/"open_predictions.csv")[-1]["actual_return"],"")

    def test_training_labels_are_aligned(self):
        rows = [r for k in LIMITS for r in read(OUT/k/"signals.csv")]
        fits = [r for k in LIMITS for r in read(OUT/k/"increment_fits.csv")]
        self.assertEqual([r["first_prediction"] for r in fits],[r["date"] for r in rows[::20]])
        for i,r in enumerate(rows):
            fit = fits[i//20]
            self.assertEqual(r["increment_through"],fit["label_end"])
            if i%20==0 and i>0:
                self.assertEqual(fit["label_end"],rows[i-1]["date"])
                self.assertEqual(fit["last_signal"],rows[i-2]["date"])

    def test_changing_today_cannot_change_morning_orders(self):
        # 只在内存中更改开发期倒数第二日的境内价格和量，原始文件不动。
        take = Tape.take
        def surprise(tape):
            r = take(tape)
            if r["date"]=="2022-12-29":
                if "amount" in r and "open" in r:
                    for k in ("open","high","low","close","amount"):
                        r[k]=str(float(r[k])*1.04)
                elif "sh000300_volume" in r:
                    r["sh000300_volume"]=str(4*float(r["sh000300_volume"]))
            return r
        with TemporaryDirectory() as folder, patch.object(Tape,"take",surprise):
            history = walk.stream(Path(folder),{"early":NAMES},decide,engine=CalendarModel())
            next(history)
            history.close()
            actual=read(Path(folder)/"early/signals.csv")
        expected=read(OUT/"early/signals.csv")
        self.assertEqual(actual[-2]["date"],"2022-12-29")
        for a,b in zip(actual[:-1],expected[:-1],strict=True):
            for k in ("v3_target","v36_target","control_target","eligible"):
                self.assertEqual(a[k],b[k])
            for k in (*GROUPS,"control","open_ret","close_ret"):
                self.assertAlmostEqual(float(a[k]),float(b[k]),places=9)
        for k in ("prev_close","activity","control"):
            self.assertNotEqual(actual[-1][k],expected[-1][k])

    def test_sources_and_history(self):
        lock = json.loads((ROOT/"validation_lock.json").read_text("utf-8"))
        self.assertEqual(sources(),lock["source"])
        self.assertEqual((ROOT/"validation_lock.json").read_bytes(),(OUT/"frozen.json").read_bytes())
        self.assertEqual((ROOT/"development_lock.json").read_bytes(),(OUT/"pilot/frozen.json").read_bytes())
        rows = [r for k in ("year23","year24","year25") for r in read(OUT/k/"signals.csv")]
        verify_inputs(rows)
        result=selection(json.loads((OUT/"summary.json").read_text("utf-8")))
        self.assertEqual(result,json.loads((OUT/"decision.json").read_text("utf-8")))
        self.assertEqual(all(result["checks"].values()),result["historical_candidate"]=="v36")

