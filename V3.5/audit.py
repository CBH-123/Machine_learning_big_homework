"""仅从冻结的历史输出核对仓位和收益。独立按开盘前市值与调仓成本计价。"""
import argparse
import csv
from pathlib import Path
import json
import math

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


def labels(r):
    if int(r["prior_base"]) or int(r["local_stop"]) or int(r["world_stop"]):
        return "none"
    if float(r["v3_target"])==1:
        return "screen"
    if int(r["state"])==1:
        return "extra"
    return "none"


def matched(rows,daily,seed):
    """在相同年份、趋势与可调整类别内打乱调整额。只作事后对照。"""
    rng=np.random.default_rng(seed)
    base=np.array([float(r["v3_target"]) for r in rows])
    actual=np.array([float(r["v35_target"]) for r in rows])
    draws=np.broadcast_to(base,(RUNS,len(base))).copy()
    strata={}
    for i,r in enumerate(rows):
        kind=labels(r)
        if kind=="none":
            check(base[i]==actual[i],r["date"])
            continue
        key=(r["date"][:4],kind,r["state"])
        strata.setdefault(key,[]).append(i)
    for ix in strata.values():
        shifts=(actual-base)[ix]
        if not shifts.any():
            continue
        where=np.argsort(rng.random((RUNS,len(ix))),axis=1)
        draws[:,ix] += shifts[where]
    net,dd,_=simulate(daily,draws)
    ret,draw,_=simulate(daily,actual[None,:])
    return dict(runs=RUNS,observed=float(ret[0]),observed_dd=float(draw[0]),
                random_net_p025_50_975=np.quantile(net,[.025,.5,.975]).tolist(),
                random_dd_median=float(np.median(dd)),
                fraction_at_least_actual=float(np.mean(net>=ret[0]-1e-10)))


def audit(source, dest):
    dest.mkdir(exist_ok=True,parents=True)
    comparisons,results,slices=[],{},[]
    allrows=[]
    for serial,part in enumerate((*YEARS,"comparable")):
        folder=source/part
        if part in YEARS:
            rows=read(folder/"signals.csv")
            allrows.extend(rows)
        else:
            rows=allrows
        prices=read(folder/"daily.csv")
        check(all(x["date"]==p["date"] for x,p in zip(rows,prices,strict=True)),part)
        base=np.array([float(r["v3_target"]) for r in rows])
        actual=np.array([float(r["v35_target"]) for r in rows])
        changed=(base!=actual)
        kind=np.array([r["action"] for r in rows])
        strategy={"v3":base,"v35":actual,"screen_only":np.where(kind=="screen",actual,base),
                  "extra_only":np.where(kind=="extra",actual,base)}
        weights=np.stack(list(strategy.values()))
        metrics={x["strategy"]:x for x in read(folder/"metrics.csv") if x["period"]==part}
        stats={k:dict(period=part,strategy=k,changes=int(sum(base!=w))) for k,w in strategy.items()}
        for slip,tag in ((0.,""),(.0005,"stress_"),(.001,"high_slip_")):
            nets,dds,curves=simulate(prices,weights,slip,trace=not slip)
            for j,k in enumerate(strategy):
                stats[k][tag+"net"]=float(nets[j])
                stats[k][tag+"dd"]=float(dds[j])
                if k in metrics:
                    check(abs(nets[j]-float(metrics[k][tag+"net"]))<1e-10,(part,k,tag,"net"))
                    check(abs(dds[j]-float(metrics[k][tag+"dd"]))<1e-10,(part,k,tag,"dd"))
                    if not slip:
                        expected=np.array([float(p[k+"_equity"]) for p in prices])
                        check(np.max(abs(curves[:,j]-expected))<1e-5,(part,k,"equity"))
        proof=json.loads((folder/"concentration.json").read_text("utf-8"))
        for k,other in (("screen","extra"),("extra","screen")):
            check(abs(stats[k+"_only"]["net"]-proof["net_without_"+other])<1e-10,(part,k))
        comparisons.extend(stats.values())
        results[part]=matched(rows,prices,35000+serial)
        for name in ("screen","extra"):
            for state in ("1","0","-1","all"):
                ids=[i for i,r in enumerate(rows) if labels(r)==name and (state=="all" or r["state"]==state)]
                if not ids:
                    continue
                events=[i for i in ids if changed[i]]
                gains=[float(prices[i]["next_open"])/float(prices[i]["open"])-1
                       for i in events if prices[i]["next_open"]]
                slices.append(dict(period=part,kind=name,state=state,possible=len(ids),changed=len(events),
                                   measured=len(gains),up=sum(x>0 for x in gains),
                                   mean_open_return=float(np.mean(gains)) if gains else ""))
    save(dest/"ablation.csv",comparisons)
    save(dest/"states.csv",slices)
    with (dest/"placebo.json").open("x",encoding="utf-8",newline="\n") as f:
        json.dump(results,f,indent=2,allow_nan=False)
        f.write("\n")
    print("日净值、三档成本、最大回撤及两项消融的收益均通过独立核对。")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=ROOT/"outputs")
    p.add_argument("--out",type=Path,default=ROOT/".cache/audit")
    args=p.parse_args()
    audit(args.source,args.out)

