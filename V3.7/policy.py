"""V3 基线。在盘前使用已完成的价格、ETF 和海外信息。"""
from world import BOUND

BASE = "v3"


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
