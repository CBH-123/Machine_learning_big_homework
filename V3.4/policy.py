"""V3.4 只在原版离场信号出现时，判断是否延后一个交易日。"""
from world import BOUND
from pilot.policy import BASE, PREVIOUS, original, previous, triggers, veto

CURRENT = "v34"
FEE = .0005


def exit_day(row):
    # 必须是本年度原 V3 的持仓。延持不能接力，否决永远优先。
    return bool(row["was_v3_long"] and not triggers(row)
                and not veto(row) and row["shock"] <= BOUND)


def candidate(row, threshold=FEE):
    """海外大盘下跌时，由两个开盘到开盘的预测共同确认是否维持原仓。"""
    return bool(exit_day(row) and row["index"] < 0
                and row["foreign_open"] > threshold and row["blend_open"] > 0)


def decide(row, name):
    if name == BASE:
        return original(row)
    if name == PREVIOUS:
        return previous(row)
    if name == CURRENT:
        return float(original(row) or (row["allowed"] and candidate(row)))
    raise ValueError(name)

