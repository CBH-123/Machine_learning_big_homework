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

# 开发阶段记录所有尝试，复核阶段只使用基线和一项锁定提名。
FIRST = ("relax", "extra_blend", "extra_open", "cut_open", "cut_close", "cut_gate")
SECOND = ("carry","gate_entry","warn","single_open","sector","single_both","single_close")
JOINT = ("carry_sector", "stable_carry_sector")
CANDIDATES = FIRST + SECOND + JOINT
ALL = (BASE,) + CANDIDATES


def decide(r, name):
    if name not in ALL:
        raise ValueError(name)
    if veto(r):
        return 0.
    reasons = triggers(r)
    c, o, p, g = r["close_ret"],r["open_ret"],r["blend_open"],r["gate"]
    unstable = r["veto_share"] >= .5
    if r["shock"] > BOUND:
        # 仅限首轮消融。其余候选全部保留 V3 的硬否决。
        if name=="relax" and reasons and not unstable and c>0 and p>0:
            return .5
        return 0.
    if not reasons:
        if name=="extra_blend" and p>.0015 and c>0 and g>0:
            return .5
        if name=="extra_open" and o>.0015 and c>0 and g>0:
            return .5
        if g>FEE_BUFFER and p>0:
            if name=="gate_entry":
                return .5
            if name in ("carry",*JOINT) and r["was_v3_long"]:
                # 不允许在原信号消失后连续延长。稳健版另要求删年模型中少于一半否决。
                if name!="stable_carry_sector" or not unstable:
                    return .5
        return 0.
    if (name=="warn" and unstable) or (name=="relax" and unstable and p<=0):
        return .5
    if p<=0 and ((name=="cut_open" and o<=0) or (name=="cut_close" and c<=0)
                 or (name=="cut_gate" and g<=0)):
        return .5
    if len(reasons)==1:
        if ((name=="single_open" and o<=0) or (name=="single_close" and c<=0) or
                (name=="single_both" and c<=0 and o<=0)):
            return .5
        if name in ("sector",*JOINT) and reasons==["sector"]:
            return .5
    return 1.


