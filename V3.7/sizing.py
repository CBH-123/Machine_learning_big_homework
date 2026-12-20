"""V3.7 正常退出日的仓位研究。只改变一次正常退出，不新增买入日。"""
import numpy as np

from increment import Increment
from policy import original, veto
from world import BOUND

# 先在 2020–2022 年探索两组预测，再用后续开发段比较以下固定规则。
SHORTLIST = ("dual", "balanced", "primary", "agree", "stable", "quiet")
CONTROLS = ("v3", "all_half", "p25", "v36", "p75", "p100", "q50")
NAMES = CONTROLS + SHORTLIST


def eligible(row):
    return bool(row["was_v3_long"] and not original(row) and not veto(row)
                and row["shock"]<=BOUND)


def plans(r):
    p = r["control"]+r["calendar"] > 0
    h = r["etf_open"]+r["calendar"] > 0
    q = h and r["blend_open"]>0
    same = r["control"]>0
    cool = r["sigma20"] <= r["sigma126"]
    return dict(v3=0., all_half=.5, p25=.25*p, v36=.5*p, p75=.75*p, p100=float(p),
                q50=.5*q, dual=.25*p+.5*q, balanced=.25*p+.25*q, primary=.5*p+.25*q,
                agree=.5*p+.25*(p and same), stable=.5*p+.25*(p and cool),
                quiet=.5*p+.25*(p and same and cool))


def decide(r,name):
    return plans(r)[name] if eligible(r) else original(r)


class Engine(Increment):
    """所有模型沿用 V3.6 的逐时点模型。波动率仅截至前一天开盘。"""
    def before(self,past,vec,us,world,day,pred):
        super().before(past,vec,us,world,day,pred)
        if self.year:
            prices=np.array([v[0] for v in past.cn[-127:]])
            if len(prices)!=127 or past.days[-1]>=day:
                raise ValueError("风险特征日期不合法")
            change=np.diff(np.log(prices))
            self.vol=(float(change[-20:].std(ddof=1)),float(change.std(ddof=1)))

    def signals(self,row):
        extra=super().signals(row)
        return dict(**extra,sigma20=self.vol[0],sigma126=self.vol[1],
                    eligible=int(eligible(row)),p_score=extra["control"]+extra["calendar"],
                    etf_adjusted=row["etf_open"]+extra["calendar"])

