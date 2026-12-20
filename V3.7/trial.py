"""隔离历史回放，逐级校验开发规则。任何阶段都不接受考核行情或外部路径。"""
import argparse
import json
from datetime import datetime
from hashlib import sha256
from pathlib import Path
import numpy as np

from evaluate import summarize
from sizing import NAMES, SHORTLIST, Engine, decide
from walk import stream, save, ROOT, LIMITS
from ledger import simulate

CORE = ("model.py","walk.py","world.py","policy.py","increment.py","evaluate.py",
        "sizing.py","ledger.py","trial.py","inputs.sha256","rebuild_tcn.py","tcn_core.py","tcn_train.py")
PRIOR = "dual"


def dump(p,d):
    with p.open("x",encoding="utf-8",newline="\n") as h:
        json.dump(d,h,indent=2,ensure_ascii=False,allow_nan=False)
        h.write("\n")


def source():
    return {f:sha256((ROOT/f).read_bytes()).hexdigest() for f in CORE}


def choices(rows):
    return [[r["date"],*[r[k+"_target"] for k in NAMES]] for r in rows if r["eligible"]]


def seal(dest,filename,data,verify):
    out=dest/filename
    dump(out,data)
    if verify and out.read_bytes()!=(ROOT/filename).read_bytes():
        raise ValueError(f"{filename} 不一致，未读取后续行情")


def weights(rows,k):
    return np.array([x[k+"_target"] for x in rows],float)


def same_budget(v3,p,actual):
    """只用于事后评价。V3.6 原有延持日期等额分配相同的额外仓位日。"""
    mask=p!=v3
    total=(actual-v3).sum()
    if not mask.any() or total<=0:
        raise ValueError("没有用于对照的延持仓位")
    budget=min(float(total),float(mask.sum()))
    return v3+mask*(budget/mask.sum()),v3+(actual-v3)*(budget/total)


def undo(bars,actual,base,slip=0.):
    """逐次测试恢复基准的净影响，再同时恢复最有利的 1、3 次。"""
    indices=np.flatnonzero(actual!=base)
    block=np.tile(actual,(len(indices)+2,1))
    block[1]=base
    block[2+np.arange(len(indices)),indices]=base[indices]
    ret,_,_=simulate(bars,block,slip)
    best=[indices[j] for j in np.argsort(ret[2:],kind="stable") if ret[j+2]<ret[0]-1e-10]
    remove=np.tile(actual,(2,1))
    for w,count in zip(remove,(1,3)):
        w[best[:count]]=base[best[:count]]
    ex=simulate(bars,remove,slip)[0]-ret[1]
    return dict(changed=len(indices),helpful=len(best),net_gap=float(ret[0]-ret[1]),
                ex1=float(ex[0]),ex3=float(ex[1]),top_dates=[bars[j]["date"] for j in best[:3]])


def choose(out,history,bars):
    if history[-1]["date"]!="2024-12-31":
        raise ValueError("禁止在锁定后的年份重选")
    by_year=np.array([int(r["date"][:4]) for r in history])
    v3,p=weights(history,"v3"),weights(history,"v36")
    records=[]
    for name in SHORTLIST:
        actual=weights(history,name)
        wins=recent=budget=0
        gaps=[]
        for year in range(2020,2025):
            mask=by_year==year
            prices=[b for b,m in zip(bars,mask,strict=True) if m]
            same,scaled=same_budget(v3[mask],p[mask],actual[mask])
            plans=np.stack([v3[mask],p[mask],same,actual[mask],scaled])
            nominal=simulate(prices,plans)[0]
            stress=simulate(prices,plans,.0005)[0]
            passed=all(x[3]>max(x[:2])+1e-10 for x in (nominal,stress))
            wins+=int(passed)
            recent+=int(passed and year>=2023)
            budget+=int(nominal[4]>nominal[2]+1e-10)
            gaps.append(float(nominal[3]-nominal[1]))
        ex=undo(bars,actual,p,.0005)
        records.append(dict(rule=name,recent_two=recent,years=wins,equal_budget_years=budget,
                            net_ex_three=ex["ex3"],**{f"gap_{i+2020}":v for i,v in enumerate(gaps)}))
    # 预先给出优先级，不将复核年分数用于选型。
    keys=("recent_two","years","equal_budget_years","net_ex_three")
    best=max(records,key=lambda r:tuple(r[k] for k in keys))
    save(out/"selection.csv",records)
    return best["rule"]


def decision(info,whole,last):
    def exceeds(period,base):
        tbl=info[period]
        a,b=tbl["v37"],tbl[base]
        return bool(all(a[k]>b[k]+1e-10 for k in ("net","stress_net","high_slip_net")))
    def drawdown(period,base):
        a,b=info[period]["v37"],info[period][base]
        return bool(all(a[k]<=b[k]+1e-10 for k in ("dd","stress_dd")))
    def checks(base):
        return dict(annual=sum(exceeds(y,base) for y in ("year23","year24","year25"))>=2,
                    all_costs=exceeds("comparable",base),last_costs=exceeds("year25",base),
                    all_risk=drawdown("comparable",base),last_risk=drawdown("year25",base),
                    ex_three=whole[base]["ex3"]>1e-10,last_ex_one=last[base]["ex1"]>1e-10)
    tests={k:checks(k) for k in ("v3","v36")}
    tests["timing"]={k:stats["matched_p"]["net_gap"]>1e-10 for k,stats in (("all",whole),("last",last))}
    return dict(checks=tests,pass_all=all(all(group.values()) for group in tests.values()))


def analysis(folder,rows,bars):
    b,p,w=map(lambda n:weights(rows,n),("v3","v36","v37"))
    result={k:undo(bars,w,base) for k,base in (("v3",b),("v36",p))}
    same,scaled=same_budget(b,p,w)
    result["matched_p"]=undo(bars,scaled,same)
    dump(folder/"restored.json",result)
    return result


def replay(dest,stage="early"):
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError("请指定一个空目录")
    end={"early":"early","develop":"year24","review":"year25"}[stage]
    code=source()
    engine=Engine()
    winner=None
    def locked_plan(row,name):
        return decide(row,winner if name=="v37" else name)
    schedules={k:NAMES for k in LIMITS}
    schedules["year25"]=NAMES+("v37",)
    stream_rows=stream(dest,schedules,locked_plan,through=end,engine=engine)
    reports={}
    signals=[]
    prices=[]
    start=0
    for expected in LIMITS:
        k,rows,bars=next(stream_rows)
        if k!=expected:
            raise ValueError("分区错位")
        signals.extend(rows)
        prices.extend(bars)
        save(dest/k/"increment_fits.csv",engine.log[start:])
        start=len(engine.log)
        if k=="early":
            seal(dest,"early_lock.json",dict(source=code,last=rows[-1]["date"],prior=PRIOR,
                  shortlist=list(SHORTLIST),order=list(NAMES),proposals=choices(rows),
                  criterion="按最近两年、五年同时超过 V3 和 V3.6 的年度数，再同预算领先年数，再加滑点撤销前三次的净收益差排序。"),
                 stage!="early")
        if k=="year24":
            winner=choose(dest,signals,prices)
            print("锁定候选",winner,flush=True)
            seal(dest,"frozen.json",dict(source=code,last=rows[-1]["date"],rule=winner,
                  order=list(NAMES),proposals=choices(signals),
                  criteria="对 V3 和 V3.6 各自达到至少两年及全段、末段三档成本净收益领先，两档回撤不增加。全段撤三次、末段撤一次仍领先，且全段和末段同预算对照领先。"),
                 stage=="review")
        names=NAMES
        if k=="year25":
            # 生成末段时所有事前固定的对照都同时出信号，最终列只能来自已锁定的规则。
            for r in signals:
                r["v37_target"]=r[winner+"_target"]
            names=NAMES+("v37",)
        stats,_=summarize(dest/k,k,rows,bars,names)
        reports[k]={s["strategy"]:s for s in stats if s["period"]==k}
        print(k," ".join(f"{n} {reports[k][n]['net']:.2%}" for n in ("v3","v36",PRIOR)),flush=True)
        if k==end:
            break
    stream_rows.close()
    if source()!=code:
        raise ValueError("运行中源码改变")
    if stage!="review":
        return
    # 早期和开发期档位均已写出，v37 只是锁定候选别名，不会重新计算过去的仓位。
    offset=LIMITS["early"][3]
    full=dest/"comparable"
    rows,bars=signals[offset:],prices[offset:]
    for k in ("year23","year24"):
        reports[k]["v37"]=reports[k][winner]
    stats,_=summarize(full,"comparable",rows,bars,names)
    save(full/"signals.csv",rows)
    reports["comparable"]={x["strategy"]:x for x in stats if x["period"]=="comparable"}
    whole=analysis(full,rows,bars)
    n=LIMITS["year25"][3]
    last=analysis(dest/"year25",rows[-n:],bars[-n:])
    outcome=decision(reports,whole,last)
    dump(dest/"decision.json",dict(candidate=winner,**outcome))
    print("通过全部条件",outcome["pass_all"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=["early","develop","review"],default="early")
    p.add_argument("--out",type=Path,default=ROOT/".cache"/datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    args=p.parse_args()
    print("输出目录",args.out,flush=True)
    replay(args.out,args.stage)

