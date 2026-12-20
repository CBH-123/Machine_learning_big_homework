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
CURRENT = "v35"
TYPES = ("screen", "extra")


def action(r):
    """只处理前一日 V3 为空仓的机会，不改变 V3 的离场日与持仓日。"""
    if r["prior_base"] or veto(r) or r["shock"] > BOUND:
        return "unchanged", 0.
    if original(r):
        if r["macro_global"] < 0 and r["blend_open"] < FEE_BUFFER:
            return "screen", -.5
        return "unchanged", 0.
    if r["state"] != 1 or r["blend_open"] <= 0:
        return "unchanged", 0.
    # 固定费用门槛与历史预测均值各给 1/4 仓，低于零时不得触发。
    score = r["foreign_open"]
    votes = int(score > FEE_BUFFER) + int(score > max(0., r["foreign_mean"]))
    return ("extra", .25 * votes) if votes else ("unchanged", 0.)


def decide(r, name):
    base = original(r)
    if name == BASE:
        return base
    if name != CURRENT:
        raise ValueError(name)
    kind, change = action(r)
    if kind == "unchanged":
        return base
    limit = r[kind+"_limit"]
    if limit not in (0.,.25,.5):
        raise ValueError("调整上限不合法")
    return base + max(-limit,min(limit,change))



