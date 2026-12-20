"""开盘到次日开盘的条件收益模型。仅学习已经到期的历史预测任务。"""
from collections import deque
import math

import numpy as np

# 组内等权。用于提取市场共同变化，不按历史收益给海外资产排名。
GROUPS = (
    ("^GSPC","^DJI","^NDX","^NYA","^MID"),
    ("ASHR","CNYA","KBA","GXC","FXI"),
    ("KWEB","BABA","JD","NTES","BIDU"),
    ("SMH","AMD","NVDA","TSM","ASML","MU"),
    ("ICLN","LIT","TAN","FAN","QCLN"),
    ("XLB","XME","COPX","PICK"),
    ("IWF","VUG","VGT"),
    ("IWD","VTV","RSP"),
    ("XLP","XLU","XLV"),
    ("HYG","JNK","EMB"),
    ("SHY","IEF","LQD"),
    ("FXA","FXC","FXE","FXB"),
)


def market(past):
    """按昨收和过去 20、60 日收盘均值判断状态。"""
    series = np.asarray(past.cn[-121:])
    op, close = series[:,0], series[:,3]
    ma20, ma60 = close[-20:].mean(), close[-60:].mean()
    bull = close[-1] > ma60 and ma20 > ma60
    bear = close[-1] < ma60 and ma20 < ma60
    state = 1 if bull else (-1 if bear else 0)
    vol = max(.01, float(np.std(np.diff(np.log(op[-21:])))))
    trend = [math.log(close[-1]/ma60), math.log(ma20/ma60),
             math.log(close[-1]/close[0]), vol]
    return state, vol, trend


def equities(curr, prev, us):
    def logret(k):
        return math.log(float(curr[k+"_close"])/float(prev[k+"_close"]))
    def body(k):
        if curr["date"] == prev["date"]:
            return 0.
        return math.log(float(curr[k+"_close"])/float(curr[k+"_open"]))
    levels = []
    for f in (logret,body):
        group = [np.mean([f(k) for k in cols]) for cols in GROUPS]
        broad = group[0]
        levels.extend([broad,group[1]-broad,group[2]-group[1],group[3]-broad,
                       group[4]-broad,group[5]-broad,group[6]-group[7],
                       group[7]-group[8],group[9]-group[10],group[11]])
    levels += [logret("^VIX9D")-logret("^VIX3M"),logret("UUP"),us["VIX"]]
    return np.array(levels)


def overnight(past, vec, us, trend):
    """境内量价、已实现跳空与最新境外风险变化。"""
    op,_,_,cl,_,_ = np.asarray(past.cn[-61:]).T
    gaps = np.log(op[1:]/cl[:-1])
    bodies = np.log(cl[1:]/op[1:])
    broad = vec["index"]
    sector = past.cycle[-1]
    china = np.mean([us[k] for k in ("ASHR","KWEB","CNXT")])
    return np.r_[broad, sector, us["IXIC"]-broad, china-broad, us["CNXT"]-vec["x"][0],
                 us["VIX"], gaps[-1], gaps[-5:].mean(), gaps[-20:].mean(),
                 bodies[-1], bodies[-5:].mean(), bodies[-20:].mean(),
                 vec["x"][[0,2,4,16,19,24]], trend]


def fit_one(features, response, weights):
    """带权岭回归。按训练段做标准化，正则项随有效权重总和同比例放大。"""
    w = weights/weights.sum()
    mu = w @ features
    scale = np.maximum(np.sqrt(w @ np.square(features-mu)), 1e-8)
    x = np.clip((features-mu)/scale,-4,4)
    center = w @ x
    x -= center
    intercept = w @ response
    beta = np.linalg.solve((x.T*w)@x + np.eye(x.shape[1]),(x.T*w)@(response-intercept))
    def predict(z):
        return float((np.clip((z-mu)/scale,-4,4)-center)@beta + intercept)
    return predict


class EntryModel:
    def __init__(self):
        self.old = None
        self.data = deque(maxlen=1261)
        self.predictors = {}
        self.count = 0
        self.fits = []
        self.year = None
        self.features = None

    def open_year(self, day):
        self.year = day[:4]

    def finish_year(self, rows, prices):
        if prices[-1]["date"] != rows[-1]["date"] or rows[-1]["date"][:4] != self.year:
            raise ValueError("年度错位")

    def fit(self, past, day):
        old = list(self.data)
        known = old[:-1]
        n = len(known)
        if n < 240 or [row[0] for row in old] != past.days[-n-1:] or not old[-1][0] < day:
            raise ValueError("新模型的开盘标签尚未到期")
        opens = np.asarray([r[0] for r in past.cn[-n-1:]])
        y = opens[1:]/opens[:-1]-1
        # 同时学习方向和波动率标准化后的收益，限制极端行情的权重。
        vol = np.array([row[2] for row in known])
        response = .5*(np.sign(y)+np.clip(y/vol,-2,2))
        states = np.array([row[1] for row in known])
        for name in known[0][3]:
            x = np.stack([row[3][name] for row in known])
            for state in (None,-1,0,1):
                weights = np.ones(n) if state is None else 1.+(states==state)
                self.predictors[name,state] = fit_one(x,response,weights)
        self.fits.append(dict(first_prediction=day, first_signal=known[0][0],
                              last_signal=known[-1][0],label_end=old[-1][0], n=n,
                              bull=int(sum(states==1)),bear=int(sum(states==-1)),
                              sideways=int(sum(states==0))))

    def before(self, past, vec, us, world, day, pred):
        if max(us["date"],world["date"],past.days[-1]) >= day:
            raise ValueError("盘前信息越界")
        prev = self.old or world
        self.old = world
        if len(past.funds) < 20:
            return
        state, vol, trend = market(past)
        features = dict(macro=equities(world,prev,past.us_ret[-1]),
                        gap=overnight(past,vec,past.us_ret[-1],trend))
        if day >= "2020-01-01":
            if self.count % 20 == 0:
                self.fit(past,day)
            self.count += 1
            values = dict(state=state, trailing_vol=vol, entry_through=self.fits[-1]["label_end"])
            for key,x in features.items():
                values[key+"_global"] = self.predictors[key,None](x)*vol
                values[key+"_state"] = self.predictors[key,state](x)*vol
            self.features = values
        self.data.append((day,state,vol,features))

    def signals(self, r):
        if self.year != r["date"][:4] or self.features["entry_through"] >= r["date"]:
            raise ValueError("无有效预测")
        return self.features

