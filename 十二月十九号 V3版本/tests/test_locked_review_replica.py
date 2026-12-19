"""对隔离重算器的合成样例。原模型的输入文件和账户都不参与这些断言。"""
import unittest
from datetime import date, timedelta

import numpy as np

from experiments.locked_review import replica


class ReplicaTests(unittest.TestCase):
    def test_feed_only_takes_todays_prices_after_decision(self):
        from io import StringIO
        source = StringIO("date,open,close\n2025-10-09,1,2\n2025-10-10,4,5\n")
        feed = replica.Tape(source)
        self.assertEqual(feed.day, "2025-10-09")
        self.assertEqual(source.getvalue()[source.tell():4+source.tell()], ",1,2")
        self.assertEqual(feed.before("2025-10-10")["open"], "1")
        self.assertEqual(source.getvalue()[source.tell():4+source.tell()], ",4,5")
        self.assertEqual(feed.before("2025-10-10")["close"], "2")

    def test_unseen_day_cannot_enter_today(self):
        from io import StringIO
        feed = replica.Tape(StringIO("date,open\n2025-10-10,4\n"))
        with self.assertRaises(ValueError):
            feed.before("2025-10-10")

    def test_known_price_and_cash_ledger(self):
        wallet = replica.Ledger()
        first = wallet.post("2025-10-10", 1, 100., 97.)
        self.assertAlmostEqual(first["equity"], 100000*0.97/1.0005, places=7)
        second = wallet.post("2025-10-13", 0, 105., 90.)
        self.assertAlmostEqual(second["equity"], 100000*1.05*.9995/1.0005, places=7)
        self.assertEqual(wallet.post("2026-10-23", 1, 5., 12.)["equity"], second["equity"])
        self.assertEqual(len(wallet.orders), 2)
        with self.assertRaises(ValueError):
            wallet.post("2026-10-23", 0, 5., 15.)

    def test_label_switch_at_refit(self):
        rng = np.random.default_rng(3)
        history = replica.Inputs()
        history.cn = rng.uniform(10, 12, size=(1400, 6)).tolist()
        history.vectors = [dict(x=rng.normal(size=25), gate=rng.normal(size=29), etf=rng.normal(size=16))
                           for _ in range(len(history.cn))]
        context = history.vectors[-6]
        old = replica.fit(history, len(history.cn)).forecast(context)
        history.vectors[-1]["gate"] *= 4
        history.vectors[-1]["etf"] *= 9
        updated = replica.fit(history, len(history.cn)).forecast(context)
        self.assertEqual(old, updated)
        history.cn[-1][3] += 1.
        revised = replica.fit(history, len(history.cn)).forecast(context)
        self.assertNotEqual(updated["ridge"], revised["ridge"])
        self.assertEqual(updated["gate"], revised["gate"])

    def test_timezones_follow_actual_dates(self):
        self.assertEqual(replica.assumed_bjt("2025-10-09"), "2025-10-10 06:00")
        self.assertEqual(replica.assumed_bjt("2025-12-11"), "2025-12-12 07:00")
        replica.validate_clock("2025-10-10", "2025-10-09", "2025-10-09", "2025-10-09")
        for wrong in [("2025-10-10", "2025-10-09", "2025-10-09"),
                      ("2025-10-09", "2025-10-10", "2025-10-09"),
                      ("2025-10-09", "2025-10-09", "2025-10-10")]:
            with self.assertRaises(ValueError):
                replica.validate_clock("2025-10-10", *wrong)

    def test_label_endpoints_and_no_same_day_answers(self):
        rng = np.random.default_rng(928)
        n = 1290
        opening = rng.lognormal(0., .025, n)
        close = rng.lognormal(0., .015, n)
        a, b = replica.targets(opening, close)
        self.assertEqual(a.shape, (1260,))
        self.assertAlmostEqual(a[-1], close[-1]/close[-2]-1)
        self.assertAlmostEqual(b[-1], opening[-1]/opening[-2]-1)
        calendar = [str(date(2016, 1, 1)+timedelta(days=i)) for i in range(n+1)]
        us = [""]+calendar[:-1]
        rows = replica.training_log(1, calendar[-1], calendar[:-1], us[:-1])
        self.assertEqual(len(rows), 2520)
        self.assertEqual(rows[1259]["feature_date"], calendar[-3])
        self.assertEqual(rows[-1]["feature_date"], calendar[-4])
        self.assertEqual(rows[-1]["decision_session"], calendar[-3])
        self.assertEqual(rows[-1]["label_end"], calendar[-2])
        with self.assertRaises(ValueError):
            replica.training_log(1, calendar[-2], calendar[:-1], us[:-1])

    def test_filters_and_price_trigger(self):
        row = dict(ridge=.0016, utility=.51, index=0., sector=0., rank=.5, etf_z=.7, gate=.005, volume63=0., shock=0.)
        self.assertEqual(replica.signal(row), (1, "price", ""))
        self.assertEqual(replica.signal(dict(row, ridge=.0015)), (0, "", ""))
        self.assertEqual(replica.signal(dict(row, ridge=-.001, rank=.8)), (1, "rank", ""))
        self.assertEqual(replica.signal(dict(row, gate=-.003, volume63=-2., shock=1.6)),
                         (0, "price", "gate|volume|world"))

    def test_use_known_past_only_for_risk_normalization(self):
        arr = np.linspace(.001, .12, 1300)
        prices = np.exp(np.cumsum(arr))
        sigma = replica.pre_entry_risk(prices)
        self.assertEqual(len(sigma), 1260)
        self.assertAlmostEqual(sigma[-1], max(.01, np.std(np.diff(np.log(prices[-23:-2])))))
        prices[-2:] *= .1
        np.testing.assert_array_equal(sigma, replica.pre_entry_risk(prices))
