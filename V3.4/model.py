"""V3.4 的因果特征。沿用 V3 的基础预测和 V3.2 的三个辅助模型。"""
from collections.abc import Callable
from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

N, STEP = 1260, 20
SYMBOLS = ("GSPC", "IXIC", "DJI", "SPY", "ASHR", "CNXT", "VIX", "KWEB")
FUNDS = (("sz159915", "sz399006"), ("sh510300", "sh000300"),
         ("sh510500", "sh000905"), ("sh510050", "sh000016"))
UTILITY = [0, 2, 4, 11, 14, 15, 22, 24]
GATE = [0, 2, 4, 10, 11, 14, 15, 16, 17, 18, 22, 24]


def scale_window(x, n=126):
    a = np.asarray(x[-n-1:], float)
    return (a[-1]-a[:-1].mean(axis=0))/np.maximum(np.std(a[:-1], axis=0), 1e-9)


def candle(data):
    o, h, low, c, v, a = np.asarray(data[-61:]).T
    ret = c[1:]/c[:-1]-1
    z = [c[-1]/c[-1-w]-1 for w in (1, 2, 5, 10, 20)]
    z.extend(ret[-k-1] for k in (1, 2, 3))
    z.extend(c[-1]/np.mean(c[-w:])-1 for w in (5, 10, 20, 60))
    z.extend(np.std(ret[-w:], ddof=1) for w in (5, 10, 20))
    z.extend(((c[-1]-o[-1])/o[-1], (h[-1]-low[-1])/c[-1],
              (h[-1]-max(c[-1], o[-1]))/c[-1], (min(c[-1], o[-1])-low[-1])/c[-1],
              v[-1]/np.mean(v[-5:])-1, v[-1]/np.mean(v[-20:])-1, np.log((v[-1]+1)/(v[-2]+1)),
              a[-1]/np.mean(a[-20:])-1, np.log((a[-1]+1)/(a[-2]+1)),
              (c[-1]-min(low[-20:]))/max(1e-12, max(h[-20:])-min(low[-20:]))))
    return np.asarray(z)


class History:
    """before 只看过往境内行情，在当天指令落盘后调用 reveal。"""

    def __init__(self):
        self.days, self.cn, self.vectors = [], [], []
        self.volume, self.relative, self.premium, self.funds = [], [], [], []
        self.us_ret, self.cycle, self.domestic = [], [], []
        self.last_us = None

    def reveal(self, p, q, vector):
        day = p["date"]
        if self.days and day <= self.days[-1]:
            raise ValueError("指数日历没有前进")
        if (q is None) != (day < "2018-01-01") or (q is not None and q["date"] != day):
            raise ValueError(f"{day} 境内辅助行情缺失或错位")
        values = [float(p[k]) for k in ("open", "high", "low", "close", "volume", "amount")]
        o, h, low, c, v, a = values
        if not np.isfinite(values).all() or not 0 < low <= min(o, c) <= max(o, c) <= h or min(v, a) <= 0:
            raise ValueError(f"{day} 境内行情无效")
        self.days.append(day)
        self.cn.append(values)
        self.vectors.append(vector)
        if q is None:
            return
        self.volume.append(np.log(v/np.mean([r[4] for r in self.cn[-3:]])))
        large = [np.log(float(q[k+"_close"])/float(q[k+"_open"])) for k in ("sh000300", "sh000016", "sh000001")]
        self.relative.append(np.mean(large)-np.log(c/o))
        # 中小盘相对大盘、创业板相对宽基的日内差异。当日收盘后才能入库。
        small = [np.log(float(q[k+"_close"])/float(q[k+"_open"])) for k in ("sh000905","sh000852","sz399001")]
        self.domestic.append([np.mean(large), np.mean(small), np.mean(small)-np.mean(large),
                              np.mean(large)-np.log(c/o), np.mean(small)-np.log(c/o)])
        x, y = [], []
        for fund, ticker in FUNDS:
            for col, arr in (("open", x), ("close", y)):
                value = q[fund+"_"+col]
                if not value and (fund, day) != ("sz159915", "2021-02-08"):
                    raise ValueError(f"{day} 其他缺失报价")
                arr.append(np.log(float(value)/float(q[ticker+"_"+col])) if value else np.nan)
        x, y = np.array(x), np.array(y)
        prev = self.premium[-1] if self.premium else y
        self.premium.append(y)
        self.funds.append(np.stack([y-prev, y-x, x-prev, y-np.mean(self.premium[-20:], axis=0)], axis=1).ravel())

    def before(self, day, us):
        if (self.days and day <= self.days[-1]) or us["date"] >= day:
            raise ValueError(f"{day} 时间越界")
        prev = self.last_us or us
        new = us["date"] != prev["date"]
        if us["date"] < prev["date"]:
            raise ValueError("美股输入倒退")

        def body(k):
            return np.log(float(us[k])/float(us[k+"_open"])) if new else 0.

        ret = {k: np.log(float(us[k]))-np.log(float(prev[k])) for k in SYMBOLS}
        self.us_ret.append(ret)
        self.cycle.append(np.mean([body(k) for k in ("XLF", "XLI", "XLY")]))
        self.last_us = us
        if len(self.days) < 61:
            return None
        x = candle(self.cn)
        recent = np.array(self.cn[-21:])
        op, cl = recent[:, 0], recent[:, 3]
        gap, within = np.log(op[1:]/cl[:-1]), np.log(cl[1:]/op[1:])
        local = [*x[GATE], gap[-1], gap[-5:].mean(), within[-5:].mean(), gap.mean(), within.mean()]
        global_x = [ret[k] for k in ("SPY", "IXIC", "ASHR", "CNXT", "VIX", "KWEB")]
        global_x += [ret[k]/(np.std([a[k] for a in self.us_ret[-20:]])+1e-6) for k in ("SPY", "IXIC")]
        global_x += [body("SPY"), body("CNXT"), ret["CNXT"]-np.log(cl[-1]/cl[-2]), ret["IXIC"]-ret["SPY"]]
        record = dict(x=x, gate=np.array(local+global_x))
        if day<"2014-09-01":
            del record["gate"]
        if day>="2018-01-01":
            record["index"] = np.mean([ret[k] for k in ("GSPC","IXIC","DJI")])
            record["sector"] = self.cycle[-1]/np.std(self.cycle[-127:-1])
            record["style"] = scale_window(self.relative) if len(self.relative)>=127 else 0.
        # 与 V3 相同，只让至少有 150 条历史境内辅助行情的样本参与 ETF 拟合。
        if len(self.funds) >= 150:
            broad = np.mean([ret[k] for k in ("GSPC","IXIC","DJI")])
            chinese = np.mean([ret[k] for k in ("CNXT","KWEB","ASHR")])
            daily = np.array(self.domestic[-5:])
            record["local"] = np.r_[daily[-1], daily.mean(0), self.volume[-1], x[[0,2,11,14,15,22,24]]]
            record["foreign"] = np.r_[broad, ret["IXIC"]-broad, chinese, chinese-broad,
                                      ret["VIX"], self.cycle[-1], body("CNXT"), body("SPY"),
                                      ret["CNXT"]-x[0], ret["KWEB"]-ret["ASHR"]]
            record.update(
                etf=np.nan_to_num(np.clip(scale_window(self.funds), -3., 3.), nan=0.),
                rank=(sum(v < self.relative[-1] for v in self.relative[-127:-1]) + .5) / 127.,
                volume63=scale_window(self.volume, 63))
        if not all(np.isfinite(val).all() for val in record.values()):
            raise ValueError(f"缺失输入 {day}")
        return record


def linear(x, y, penalty, normalize=True):
    if normalize:
        center, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-6)
        z = np.clip((x-center)/scale, -4, 4)
    else:
        z = x
    zx = z-z.mean(axis=0)
    coefficients = np.linalg.solve(zx.T@zx + penalty*np.eye(x.shape[1]), zx.T@(y-y.mean(axis=0)))
    intercept = y.mean(axis=0)-z.mean(axis=0)@coefficients

    def predict(row):
        a = np.clip((row-center)/scale, -4, 4) if normalize else row
        return a@coefficients+intercept
    return predict


def utility(x, y):
    x = x[:, UTILITY]
    center, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-8)
    features = np.column_stack((np.ones(len(x)), np.clip((x-center)/scale, -5, 5)))
    cost = math.atanh(.0005)

    def evaluate(beta):
        fraction = expit(features@beta)
        trade = np.diff(np.r_[0., fraction, 0.])
        magnitude = np.hypot(trade, .02)
        objective = (-np.log1p(fraction*y).sum()+cost*(magnitude-.02).sum())/len(y)
        gradient = -y/(1+fraction*y) - cost*np.diff(trade/magnitude)
        grad = features.T@(gradient*fraction*(1-fraction))/len(y)
        return objective+.00005*(beta@beta), grad+.0001*beta

    result = minimize(evaluate, np.zeros(features.shape[1]), jac=True, method="L-BFGS-B",
                      options={"ftol": 1e-11, "gtol": 1e-8, "maxiter": 100})
    if not result.success:
        raise ValueError("持仓模型未收敛")
    return lambda row: float(expit(np.r_[1., np.clip((row[UTILITY]-center)/scale, -5, 5)]@result.x))


@dataclass
class Model:
    close: Callable
    opening: Callable
    willingness: Callable
    risk: Callable
    flow: Callable
    trace: dict
    experts: tuple

    def enhanced(self, row):
        # 每组独立拟合相同期限的收盘和开盘收益，组间等权，保留单组预测供核查。
        out = {}
        for name, close, opening in self.experts:
            out[name+"_close"] = float(close(row[name]))
            out[name+"_open"] = float(opening(row[name]))
        for horizon in ("close","open"):
            out["multi_"+horizon] = float(np.mean([out[k+"_"+horizon] for k,_,_ in self.experts]))
        return out

    def predict(self, row):
        x = row["x"]
        return dict(close_ret=float(self.close(x)), open_ret=float(self.opening(x)),
                    utility=self.willingness(x), gate=float(self.risk(row["gate"]).mean()),
                    etf=float(self.flow(row["etf"]).mean()) if self.flow is not None else None)


def samples(past):
    """t 日开盘前有 t 条已知日线。切片右端不包含在样本内。"""
    t = len(past.days)
    if t < N+22 or t != len(past.cn) or t != len(past.vectors):
        raise ValueError("过往价格与盘前特征不完整")
    bars = np.asarray(past.cn[-N-1:])
    op, cl = bars[:, 0], bars[:, 3]
    # 收盘标签 C[i]/C[i-1]-1，最后一行特征对应 i=t-1。
    x_close = np.stack([r["x"] for r in past.vectors[-N:]])
    # 开盘标签 O[i+1]/O[i]-1，最后一行特征对应 i=t-2，答案于 t-1 揭晓。
    rows_open = past.vectors[-N-1:-1]
    return x_close, cl[1:]/cl[:-1]-1, rows_open, op[1:]/op[:-1]-1


def fit(past, day):
    if not past.days or past.days[-1] >= day:
        raise ValueError("训练不能使用目标日或未来行情")
    x, y, rows, opening = samples(past)
    ox = np.stack([v["x"] for v in rows])
    valid = np.array(["gate" in v for v in rows])
    gx = np.stack([v["gate"] for v in rows if "gate" in v])
    use = np.array(["etf" in v for v in rows])
    nf = int(use.sum())
    op = np.asarray(past.cn[-N-22:])[:, 0]
    raw = np.diff(np.log(op[-N-1:]))
    risk_y = np.column_stack((raw.clip(-.05, .05), np.sign(raw)*.016))[valid]
    # 每行波动率只用该行开盘前已完成的 20 个开盘收益。
    windows = np.lib.stride_tricks.sliding_window_view(np.diff(np.log(op[:-2])), 20)
    scaled = raw / np.maximum(windows.std(axis=1), .01)
    flow_y = np.column_stack((scaled.clip(-2., 2.), np.sign(raw)))[use]
    d = past.days
    trace = dict(first_prediction=day, trained_through=d[-1], n=N, etf_n=nf,
                 close_first_signal=d[-N], close_last_signal=d[-1], close_label_end=d[-1],
                 open_first_signal=d[-N-1], open_last_signal=d[-2], open_label_end=d[-1])
    experts = []
    price = linear(x, y.clip(-.05, .05), N)
    opening_model = linear(ox, opening.clip(-.05, .05), N)
    willingness = utility(ox, opening)
    risk = linear(gx, risk_y, len(gx))
    # 只为 2020 年前推模拟预热 ETF 预测，达到 200 条后启用。
    if nf < 200:
        return Model(price, opening_model, willingness, risk, None, trace, ())
    if not use[-1]:
        raise ValueError("无法训练 ETF 模型")
    fx = np.stack([v["etf"] for v in rows if "etf" in v])
    # 每组用相同的成熟窗口，收盘样本和开盘样本在时间上相差一日。
    close_rows = past.vectors[-N:]
    available = np.array(["etf" in r for r in close_rows])
    for name in ("local","foreign","etf"):
        cx = np.stack([r[name] for r in close_rows if "etf" in r])
        ax = np.stack([r[name] for r in rows if "etf" in r])
        experts.append((name, linear(cx, y[available].clip(-.05,.05), len(cx)),
                        linear(ax, opening[use].clip(-.05,.05), len(ax))))
    trace["extra_close_n"] = len(cx)
    trace["extra_open_n"] = nf
    return Model(price, opening_model, willingness, risk,
                 linear(fx, flow_y-flow_y.mean(axis=0), 4*nf, False), trace, tuple(experts))

