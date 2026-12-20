"""V3 基线及历史实验。在盘前使用已完成的价格、ETF 和海外信息。"""
from world import BOUND

BASE = "v3"
FEE_BUFFER = .001


def triggers(r):
    reasons = []
    if r["close_ret"] > .0015 and r["utility"]>.5:
        reasons.append("price")
    if r["index"]<-.01:
        reasons.append("index")
    if r["sector"] < -1:
        reasons.append("sector")
    if r["rank"]>.75:
        reasons.append("rank")
    if r["etf_z"]>1.5:
        reasons.append("etf")
    return reasons


def veto(r):
    return r["gate"]<=-.003 or r["volume63"] < -1.5


def original(r):
    return float(bool(triggers(r)) and not veto(r) and r["shock"]<=BOUND)

CURRENT = "v36"
MODULES = ("lighten","participate")


def proposal(row):
    """新增分数是对基准开盘收益预测的修正值。保留 V3 的全部硬否决。"""
    if veto(row) or row["shock"] > BOUND:
        return "none", 0.
    if original(row):
        if row["prior_v3"] and row["style"] < 0 and row["mean_delta"] < 0:
            return "lighten", -.5
    else:
        hurdle = .0005 if row["prior_v3"] else .001
        if row["mean_delta"] > hurdle:
            return "participate", .5
    return "none", 0.


def decide(row, name):
    initial = original(row)
    if name==BASE:
        return initial
    if name!=CURRENT:
        raise ValueError(name)
    kind, change=proposal(row)
    if not change:
        return initial
    cap=row[kind+"_limit"]
    if cap not in (0., .25, .5):
        raise ValueError("仓位上限错误")
    return initial+max(-cap,min(change,cap))

