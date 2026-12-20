"""分开评价连续持仓降仓与空仓补入。年内不改上限。"""
import math


from increment import Increment
from evaluate import account
from policy import MODULES, proposal, original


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
    for kind in MODULES:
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


def cap(count, wins, after_one, after_three):
    """近三个完整年度单独重放。至少两年领先，撤销最有利一次之后仍须领先。"""
    if count<12 or wins<2 or after_one<=1e-10:
        return 0.
    if wins==3 and after_three>1e-10:
        return .5
    return .25


def review(first, history):
    year = int(first[:4])
    if (len(history)!=3
            or [int(h["last"][:4]) for h in history] != list(range(year-len(history),year))
            or history[-1]["last"]>=first):
        raise ValueError("只能使用此前已结束的年度")
    records=[]
    for kind in MODULES:
        n=sum(len(h["data"][kind]["effects"]) for h in history)
        gains=[h["data"][kind]["log_gain"] for h in history]
        wins=sum(x>1e-10 for x in gains)
        one,_=omit(history,kind,1)
        three,dates=omit(history,kind,3)
        limit=cap(n,wins,one,three)
        records.append(dict(first_target=first,first_input=history[0]["first"],last_input=history[-1]["last"],
                            kind=kind,n=n,years=len(history),wins=wins,log_gain=math.fsum(gains),
                            ex_one=one,ex_three=three,removed=dates,limit=limit))
    return records


class Guard(Increment):
    def __init__(self):
        super().__init__()
        self.history = []
        self.checks = []
        self.limits = {k:0. for k in MODULES}

    def open_year(self,day):
        super().open_year(day)
        if self.year >= "2023":
            log = review(day,self.history[-3:])
            self.checks.extend(log)
            self.limits = {x["kind"]:x["limit"] for x in log}

    def signals(self,row):
        info = super().signals(row)
        kind,change=proposal(row|info)
        return dict(**info,action=kind,proposed_change=change,
                    **{k+"_limit":v for k,v in self.limits.items()})

    def finish_year(self,rows,prices):
        super().finish_year(rows,prices)
        self.history.append(measure(rows,prices))
