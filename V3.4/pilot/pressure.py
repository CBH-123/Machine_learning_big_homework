"""盘前估算下一次开盘的收益。只使用上一交易日及更早已揭晓的数据。"""
from collections import deque
import math

import numpy as np
from model import linear

LAG = 20
WINDOW = 1260


class Pressure:
    def __init__(self):
        self.step = 0
        self.prior = None
        self.records = deque(maxlen=WINDOW+1)
        self.fit_date = None
        self.log = []
        self.predictors = {}

    def factors(self, past, vec, us):
        """分组是为了避免高度相关的海外和境内特征互相挤占。"""
        same = self.prior is None or self.prior["date"] == us["date"]
        def ret(symbol):
            return 0. if same else math.log(float(us[symbol])/float(self.prior[symbol]))
        def body(symbol):
            return 0. if same else math.log(float(us[symbol])/float(us[symbol+"_open"]))

        broad = np.mean([ret(k) for k in ("GSPC", "IXIC", "DJI")])
        tech = np.mean([ret(k) for k in ("XLK", "IXIC", "SOX")])
        small = np.mean([ret(k) for k in ("IWM", "RUT")])
        cyc = np.mean([body(k) for k in ("XLF","XLI","XLY")])
        china = np.mean([ret(k) for k in ("ASHR","KWEB","CNXT")])
        body_spy = body("SPY")
        self.prior = us
        day = vec["x"][0]
        # 宽基、科技、风格、美股日内与隔夜、海外中国资产相对上一交易日的定价。
        abroad = [broad, tech-broad, small-broad, cyc, body_spy, broad-body_spy,
                  ret("VIX"), china-broad, ret("CNXT")-day, body("CNXT"), ret("ASHR")-ret("KWEB")]
        # 同一交易日已完成的市场风格、折溢价和最近的量价。
        fund = vec.get("etf", np.zeros(16)).reshape(4, 4)
        rel = np.array(past.domestic[-5:] or [[0.]*5])
        domestic = np.r_[rel[-1], rel.mean(0), vec["x"][[0,2,4,15,19,24]],
                         fund.mean(0), fund[0]-fund[1:].mean(0)]
        prices = np.asarray(past.cn[-21:])
        vol = max(.01, float(np.std(np.diff(np.log(prices[:,0])))))
        return {"abroad": np.array(abroad), "domestic": domestic}, vol

    def fit(self, past, day):
        # records 最后一个为 t−1 的盘前特征，t 日开盘前尚不能拿来做训练。
        prior = list(self.records)
        use = prior[:-1]
        n = len(use)
        if n < 250 or [x[0] for x in prior] != past.days[-n-1:] or not prior[-1][0] < day:
            raise ValueError("开盘标签日期错误")
        opening = np.array([v[0] for v in past.cn[-n-1:]])
        y = opening[1:] / opening[:-1] - 1
        scaled = np.clip(y / np.array([x[2] for x in use]), -2., 2.)
        # 对冲异常日以及训练期整体涨跌。固定一半权重给方向，一半给波动率标准化收益。
        response = .5 * (np.sign(y) + scaled)
        centered = response - response.mean()
        self.predictors = {k:linear(np.stack([x[1][k] for x in use]), centered, n)
                           for k in use[0][1]}
        self.log.append(dict(first_prediction=day, n=n, first_signal=prior[0][0],
                             last_signal=use[-1][0], label_end=prior[-1][0]))
        self.fit_date = prior[-1][0]

    def before(self, past, vec, us, world, day, pred):
        if us["date"] >= day or past.days[-1] >= day:
            raise ValueError("当日行情尚不可见")
        fields, vol = self.factors(past, vec, us)
        if day >= "2020-01-01" and (not self.predictors or self.step % LAG == 0):
            self.fit(past, day)
            self.step = 0
        self.current = {}
        if self.predictors:
            self.current = {k+"_edge":float(f(fields[k])*vol) for k,f in self.predictors.items()}
            self.current["edge_through"] = self.fit_date
            self.step += 1
        # 只有积累了 ETF 和境内相对表现历史的日期才能进入训练队列。
        if "etf" in vec:
            self.records.append((day, fields, vol))

    def signals(self, r):
        return self.current

