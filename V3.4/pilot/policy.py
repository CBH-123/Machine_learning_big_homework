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


PREVIOUS = "v33"
CURRENT = "v34"


def previous(r):
    """固定的 V3.3 规则，仅作对照。"""
    if veto(r) or r["shock"] > BOUND:
        return 0.
    why = triggers(r)
    if why:
        return .5 if why == ["sector"] else 1.
    can_extend = (r["was_v3_long"] and r["gate"] > FEE_BUFFER
                  and r["blend_open"] > 0 and r["veto_share"] < .5)
    return .5 if can_extend else 0.


# 每个独立调整先用相对于 V3 的半仓变化测量其历史贡献。
PROBES = ("foreign_add", "pooled_add", "foreign_cut", "pooled_cut")
DIRECTION = {key: (1 if key.endswith("_add") else -1) for key in PROBES}


def proposal(r, hurdle=FEE_BUFFER):
    foreign = r["foreign_open"]
    pooled = (foreign + r["abroad_edge"] + r["domestic_edge"]) / 3
    allowed = not veto(r) and r["shock"] <= BOUND
    add = allowed and not triggers(r) and r["blend_open"] > 0
    cut = bool(allowed and triggers(r) and r["was_v3_long"])
    return dict(pooled_score=pooled,
                foreign_add=int(add and foreign > hurdle),
                pooled_add=int(add and pooled > hurdle),
                foreign_cut=int(cut and foreign < 0),
                pooled_cut=int(cut and pooled < 0))


def adjusted(r, active):
    return original(r) + .25 * sum(DIRECTION[k]*r[k] for k in active)


def decide(r, name):
    if name == BASE:
        return original(r)
    if name == PREVIOUS:
        return previous(r)
    if name == CURRENT:
        return adjusted(r, [key for key in PROBES if r["allow_"+key]])
    raise ValueError(name)
