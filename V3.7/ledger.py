"""仅从冻结的历史输出核对仓位和收益。独立按开盘前市值与调仓成本计价。"""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
YEARS = ("year23","year24","year25")
FEE = .0005
RUNS = 10000


def read(file):
    with file.open(encoding="utf-8-sig",newline="") as handle:
        return list(csv.DictReader(handle))


def save(file, rows):
    with file.open("x",encoding="utf-8-sig",newline="") as handle:
        table=csv.DictWriter(handle,fieldnames=list(rows[0]),lineterminator="\n")
        table.writeheader()
        table.writerows(rows)


def check(ok, note):
    if not ok:
        raise ValueError(str(note))


def simulate(daily, targets, slip=0., trace=False):
    """把仓位从交易前权重调到指定净权重。连续同档允许漂移，末日不加仓。"""
    n,t = targets.shape
    check(t==len(daily) and targets.min()>=0 and targets.max()<=1,"仓位或日历错误")
    cash = np.full(n,100000.)
    units = np.zeros(n)
    peak = cash.copy()
    dd = np.zeros(n)
    prev = np.zeros(n)
    ledger = []
    buy=(1+slip)*(1+FEE)-1
    sell=(1-slip)*(1-FEE)-1
    for i,bar in enumerate(daily):
        op, cl = float(bar["open"]), float(bar["close"])
        goal = targets[:,i]
        final = i==t-1
        value = cash+units*op
        cur = units*op/value
        use = goal!=prev
        if final:
            use &= goal < cur
        cost = np.where(goal>cur,buy,sell)
        # V_after / V_before = (1 + c*w_before) / (1 + c*w_after)
        post = value*(1+cost*cur)/(1+cost*goal)
        units = np.where(use,goal*post/op,units)
        cash = np.where(use,(1-goal)*post,cash)
        close = cash + units*cl*((1+sell) if final else 1.)
        peak = np.maximum(peak,close)
        dd = np.maximum(dd,1-close/peak)
        prev = goal
        if trace:
            ledger.append(close)
    return close/100000.-1, dd, np.asarray(ledger)
