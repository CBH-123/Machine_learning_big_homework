"""V3.2 只在历史开发段比较以下固定假设，不按复核收益再挑选。"""
import math
import statistics

REFERENCE = "v31_close"
OPEN_REF = "v31_open"
ROUND_ONE = ("blend", "protect", "expand", "agree", "direct", "two_levels")
ROUND_TWO = ("overlay", "relative", "relative_overlay")
CANDIDATES = ROUND_ONE + ROUND_TWO
RULES = (REFERENCE, OPEN_REF) + CANDIDATES
ENTRY = .0015
COST = .001  # 两次单边 0.05% 的近似往返成本
DEVELOP = ("2021", "2022", "2023")


def price_signals(row):
    # 分别在同一预测期限内等权融合。盘前预测收益率，不接收当日开盘点位。
    return dict(blend_close=.5*(row["close_ret"]+row["multi_close"]),
                blend_open=.5*(row["open_ret"]+row["multi_open"]))


def decide(r, name):
    if name not in RULES:
        raise ValueError(name)
    if r["gate"] <= -.003 or r["volume63"] < -1.5:
        return 0.
    aux = r["index"] < -.01 or r["sector"] < -1 or r["rank"] > .75 or r["etf_z"] > 1.5

    def original(price):
        if aux or (price > ENTRY and r["utility"] > .5):
            return 1. if price > 0 else .5
        return 0.

    base = original(r["close_ret"])
    if name == REFERENCE:
        return base
    if name == OPEN_REF:
        return original(r["open_ret"])

    p = r["blend_open"]
    if name == "blend":  # 只换预测，入场和仓位按 V3.1 的同一规则生成
        return original(p)
    if name == "protect":  # 预测损失大于双边费用时撤销原持有指令
        return 0. if p < -COST else base
    if name == "expand":  # 允许新价格信号增加仓位
        return 1. if p > ENTRY and r["utility"] > .5 else base
    if name == "agree":  # 原有机会需通过下一开盘的收益筛查，分歧时半仓
        if not base or p < -COST:
            return 0.
        return 1. if p > 0 and base == 1. else .5
    if name in ("direct", "overlay", "relative", "relative_overlay"):
        gate = r["rolling_entry"] if name.startswith("relative") else ENTRY
        new = (1. if r["blend_close"] > 0 else .5) if p > gate else 0.
        return max(base,new) if name.endswith("overlay") else new
    if name == "two_levels":  # 强信号直接入场，较弱信号需要原有理由
        if p > ENTRY:
            return 1.
        return .5 if p > 0 and base else 0.
    raise ValueError(name)


def score(folds):
    """按每年另加单边 5bp 滑点后的净值表现，惩罚差年份和回撤。"""
    years = [math.log1p(f["stress_net"])*252/f["days"] for f in folds]
    return .5*statistics.mean(years) + .5*min(years) - .5*max(f["stress_dd"] for f in folds)


def nominate(annual):
    results = []
    for name in (REFERENCE, OPEN_REF, *CANDIDATES):
        folds = [m for m in annual if m["period"] in DEVELOP and m["strategy"]==name]
        if sorted(r["period"] for r in folds) != list(DEVELOP):
            raise ValueError("开发期缺少年度结果")
        base = {r["period"]:r for r in annual if r["strategy"]==REFERENCE and r["period"] in DEVELOP}
        wins = sum(m["stress_net"]>base[m["period"]]["stress_net"] for m in folds)
        results.append(dict(strategy=name, score=score(folds), years_won=wins,
                            worst_stress_dd=max(m["stress_dd"] for m in folds)))
    ref = results[0]
    for m in results:
        m["qualified"] = int(m["strategy"] in CANDIDATES and m["years_won"]>=2 and
                             m["score"]>ref["score"] and m["worst_stress_dd"]<=ref["worst_stress_dd"])
    results.sort(key=lambda r:(-r["qualified"], -r["score"], r["strategy"]))
    return results[0]["strategy"] if results[0]["qualified"] else None, results


def passes(candidate, base):
    """历史复核段按连续账户检验收益、回撤与成本，不能改用第二名。"""
    return (candidate["net"]>base["net"] and candidate["stress_net"]>base["stress_net"]
            and candidate["dd"]<=base["dd"] and candidate["stress_dd"]<=base["stress_dd"])

