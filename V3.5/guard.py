"""分开评价首次买入降仓和上升趋势额外买入。年内不改上限。"""
from collections import deque
import math

import numpy as np

from entry import EntryModel
from evaluate import account
from policy import TYPES, action, original


def log_value(bars, weights):
    return math.log1p(account(bars,weights,slip=.0005)[0]["net_return"])


def measure(rows, bars):
    if (len(rows)!=len(bars) or not rows or rows[0]["date"][5:7]!="01"
            or rows[-1]["date"][5:7]!="12" or any(r["date"]!=q["date"]
            or r["date"][:4]!=rows[0]["date"][:4] for r,q in zip(rows,bars,strict=True))):
        raise ValueError("年度行情错位")
    ref = [original(r) for r in rows]
    benchmark = log_value(bars,ref)
    info = {}
    for kind in TYPES:
        changed = [i for i,r in enumerate(rows) if r["action"]==kind]
        raw = ref.copy()
        for i in changed:
            raw[i] += rows[i]["proposed_change"]
        full = log_value(bars,raw)
        # 对每一次调整分别撤回，按真实调仓规则重放，避免把单次跨日损益拆散。
        effects = []
        for i in changed:
            trial = raw.copy()
            trial[i] = ref[i]
            effects.append((full-log_value(bars,trial),i))
        info[kind] = dict(base=ref, raw=raw, effects=effects, log_gain=full-benchmark)
    return dict(first=rows[0]["date"], last=rows[-1]["date"], bars=bars, data=info, base=benchmark)


def omit(history, kind, n):
    ranked = [(impact,j,i) for j,yr in enumerate(history) for impact,i in yr["data"][kind]["effects"]
              if impact>1e-10]
    removed = sorted(ranked,reverse=True)[:n]
    gains, dates = [],[]
    for j,yr in enumerate(history):
        scenario = yr["data"][kind]
        targets = scenario["raw"].copy()
        for _,slot,i in removed:
            if slot==j:
                targets[i] = scenario["base"][i]
                dates.append(yr["bars"][i]["date"])
        gains.append(log_value(yr["bars"],targets)-yr["base"])
    return math.fsum(gains),"|".join(dates)


def cap(count, wins, years, after_one, after_three, recent):
    # 小样本、少于两个盈利年、整体依赖单一事件时不修改 V3。
    if count<12 or wins<2 or after_one<=1e-10:
        return 0.
    # 大部分年份获益，剔除前三次仍领先，最近三个年度合计为正，才开放 50% 的上限。
    if 2*wins>years and after_three>1e-10 and recent>1e-10:
        return .5
    return .25


def review(first, history):
    year = int(first[:4])
    if (len(history)<3 or len(history)>5
            or [int(h["last"][:4]) for h in history] != list(range(year-len(history),year))
            or history[-1]["last"]>=first):
        raise ValueError("只能使用此前已结束的年度")
    records=[]
    for kind in TYPES:
        n=sum(len(h["data"][kind]["effects"]) for h in history)
        gains=[h["data"][kind]["log_gain"] for h in history]
        wins=sum(x>1e-10 for x in gains)
        one,_=omit(history,kind,1)
        three,dates=omit(history,kind,3)
        recent=math.fsum(gains[-3:])
        limit=cap(n,wins,len(history),one,three,recent)
        records.append(dict(first_target=first,first_input=history[0]["first"],last_input=history[-1]["last"],
                            kind=kind,n=n,years=len(history),wins=wins,log_gain=math.fsum(gains),
                            ex_one=one,ex_three=three,removed=dates,recent=recent,limit=limit))
    return records


class Guard(EntryModel):
    def __init__(self):
        super().__init__()
        self.prior = False
        self.memory = deque(maxlen=126)
        self.history = []
        self.checks = []
        self.limits = {k:0. for k in TYPES}

    def open_year(self,day):
        super().open_year(day)
        if self.year >= "2023":
            log = review(day,self.history[-5:])
            self.checks.extend(log)
            self.limits = {x["kind"]:x["limit"] for x in log}

    def signals(self,row):
        features = super().signals(row)
        mean = float(np.mean(self.memory)) if len(self.memory)>=20 else 0.
        features.update(foreign_mean=mean, mean_n=len(self.memory), prior_base=int(self.prior),
                        screen_limit=self.limits["screen"],extra_limit=self.limits["extra"])
        kind,change = action(row|features)
        self.memory.append(row["foreign_open"])
        self.prior = bool(original(row))
        return dict(**features, action=kind, proposed_change=change)

    def finish_year(self,rows,prices):
        super().finish_year(rows,prices)
        self.history.append(measure(rows,prices))

