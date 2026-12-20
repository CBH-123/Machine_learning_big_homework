"""只复核已冻结输出，不向策略传递结果，也不改动任何参数。"""
import argparse
from pathlib import Path
import json
from hashlib import sha256

import numpy as np
from ledger import ROOT, YEARS, RUNS, read, save, simulate, check
from evaluate import interval
from walk import checked

# V3.6 原隔离包 1396 天 date,v3_target,v36_target 三列逐行 LF 分隔
OLD = "b3af908180d9b7c973b62a5f24331215ecbc8fb46d3c03efd513abfa26cf6a91"


def column(data,name):
    return np.array([float(r[name]) for r in data])


def audit_signals(source):
    history=[]
    signature=sha256()
    selected=[]
    for part in ("early",*YEARS):
        inputs=checked(part)
        quotes=read(inputs["index"])
        by_day={q["date"]:q for q in read(source/part/"signals.csv")}
        for bar in quotes:
            day=bar["date"]
            if day in by_day:
                r=by_day.pop(day)
                check(history[-1][0]==r["last_cn"]==r["volume_date"]<day,day)
                check(r["trained_through"]<day and r["increment_through"]<day,day)
                check(r["us_session"]<day and r["assumed_us_bjt"]<r["decision_bjt"],day)
                changes=np.diff(np.log([p for _,p in history[-127:]]))
                s20,s126=(changes[-n:].std(ddof=1) for n in (20,126))
                check(abs(s20-float(r["sigma20"]))<1e-12 and abs(s126-float(r["sigma126"]))<1e-12,day)
                v3,v36,proposed=[float(r[k+"_target"]) for k in ("v3","v36","stable")]
                signature.update(f"{day},{v3},{v36}\n".encode("ascii"))
                active=v36!=v3
                if active:
                    check(v36==.5 and v3==0. and int(r["was_v3_long"]) and int(r["eligible"]),day)
                    check(float(r["control"])+float(r["calendar"])>0,day)
                    check(float(r["gate"])>-.003 and float(r["volume63"])>=-1.5 and float(r["shock"])<=1.5,day)
                check(proposed==v36+.25*(active and s20<=s126),day)
                if part!="early":
                    selected.append(r)
            history.append((day,float(bar["open"])))
        check(not by_day,part)
    check(signature.hexdigest()==OLD,"V3 或 V3.6 目标仓位与隔离包不一致")
    all_rows=read(source/"comparable/signals.csv")
    for a,b in zip(selected,all_rows,strict=True):
        check(all(a[k]==b[k] for k in a) and b["v37_target"]==a["stable_target"],a["date"])


def check_accounts(folder):
    daily=read(folder/"daily.csv")
    rows=[r for r in read(folder/"metrics.csv") if r["period"]==folder.name]
    names=[r["strategy"] for r in rows]
    weights=np.stack([column(daily,n+"_target") for n in names])
    for prefix,slip in (("",0.),("stress_",.0005),("high_slip_",.001)):
        net,dd,values=simulate(daily,weights,slip,trace=not slip)
        check(np.max(abs(net-column(rows,prefix+"net")))<1e-10,"净收益无法对平")
        check(np.max(abs(dd-column(rows,prefix+"dd")))<1e-10,"最大回撤无法对平")
        if slip==0:
            for j,n in enumerate(names):
                check(np.max(abs(values[:,j]-column(daily,n+"_equity")))<1e-5,"每日权益无法对平")
    return daily


def annual_equal(day,base,p,w):
    # 不借用别的年份的仓位，也不改变进入市场的日期。
    equal=base.copy()
    for year in np.unique(day):
        active=(day==year)&(base!=p)
        check(active.sum() and not ((base==p)&(w!=p)&(day==year)).any(),year)
        equal[active]=w[active].mean()
        check(abs(equal[day==year].sum()-w[day==year].sum())<1e-9,year)
    return equal


def statistic(daily,seed):
    years=np.array([r["date"][:4] for r in daily])
    v,p,w,high=[column(daily,name+"_target") for name in ("v3","v36","stable","p100")]
    uniform=annual_equal(years,v,p,w)
    constant=annual_equal(np.zeros(len(years)),v,p,w)
    # 先固定每一年 50% 和 75% 的次数，只在同一年的延持日期之间置换仓位。
    rng=np.random.default_rng(seed)
    q=np.broadcast_to(w,(RUNS,len(w))).copy()
    for y in np.unique(years):
        ix=np.flatnonzero((years==y)&(v!=p))
        q[:,ix]=w[ix][np.argsort(rng.random((RUNS,len(ix))),axis=1)]
    random=simulate(daily,q)[0]
    paths=np.stack([v,p,uniform,constant,high,w])
    ret,dd,trace=simulate(daily,paths,trace=True)
    daily_logs=np.diff(np.log(np.vstack((np.full((1,6),1e5),trace))),axis=0)
    out={}
    for j,label in enumerate(("v3","v36","annual_match","constant_match","full","v37")):
        delta=1e4*(daily_logs[:,-1]-daily_logs[:,j])
        out[label]=dict(net=float(ret[j]),max_dd=float(dd[j]),mean_open_target=float(paths[j].mean()),
                        net_gap=float(ret[-1]-ret[j]),log_gain_bp=float(delta.mean()),
                        interval95_bp=interval(delta),worst_day=float(np.expm1(daily_logs[:,j].min())))
    out["within_year_permutations"]=dict(runs=RUNS,fraction_at_least=float((random>=ret[-1]-1e-10).mean()),
                             quantiles=np.quantile(random,[.025,.5,.975]).tolist())
    out["counts"]=dict(defer=int(sum(w!=v)),at_half=int(sum(w==.5)),at_three_quarters=int(sum(w==.75)))
    return out


ASSETS={"sh000001":"上证综指","sh000016":"上证50","sh000300":"沪深300","sh000852":"中证1000",
        "sh000905":"中证500","sz399001":"深证成指"}


def cross_check(source):
    # 固定创业板指产生的每日仓位，分别按六个宽基的开盘与收盘重新计价。任何结果都不参与选型。
    quotes={r["date"]:r for k in YEARS for r in read(checked(k)["china"])}
    out=[]
    for key in (*YEARS,"comparable"):
        daily=read(source/key/"daily.csv")
        years=np.array([b["date"][:4] for b in daily])
        v,p,w,high=[column(daily,k+"_target") for k in ("v3","v36","stable","p100")]
        matched=annual_equal(years,v,p,w)
        positions=np.stack([v,p,matched,w,high])
        for code,title in ASSETS.items():
            bars=[dict(open=float(quotes[b["date"]][code+"_open"]),
                       close=float(quotes[b["date"]][code+"_close"])) for b in daily]
            check(all(min(b.values())>0 for b in bars),title)
            r,dd,_=simulate(bars,positions)
            out.append(dict(period=key,ticker=code,asset=title,v3=r[0],v36=r[1],matched=r[2],v37=r[3],
                        p100=r[4],gap_v36=r[3]-r[1],gap_match=r[3]-r[2],
                        dd_v36=dd[1],dd_v37=dd[3],dd_p100=dd[4]))
    return out


def inspect(source,dest):
    audit_signals(source)
    studies={}
    risk=[]
    for i,k in enumerate(("early",*YEARS,"comparable")):
        daily=check_accounts(source/k)
        studies[k]=statistic(daily,1370+i)
        for name in ("v3","v36","p75","p100","stable"):
            equity=np.r_[1e5,column(daily,name+"_equity")]
            ret=equity[1:]/equity[:-1]-1
            risk.append(dict(period=k,strategy=name,vol252=ret.std(ddof=1)*np.sqrt(252),
                        worst20=(equity[20:]/equity[:-20]-1).min(),
                        worst63=(equity[63:]/equity[:-63]-1).min()))
    changes=[]
    source_rows=read(source/"comparable/signals.csv")
    for i,(s,b) in enumerate(zip(source_rows,daily,strict=True)):
        check(b["date"]==s["date"],s["date"])
        if s["v36_target"]!=s["v3_target"]:
            changes.append(dict(date=s["date"],p_score=s["p_score"],sigma20=s["sigma20"],
                  sigma126=s["sigma126"],v36=s["v36_target"],v37=s["v37_target"],
                  open_to_next=float(daily[i+1]["open"])/float(b["open"])-1 if i+1<len(daily) else ""))
    cross=cross_check(source)
    dest.mkdir(parents=True,exist_ok=True)
    save(dest/"decisions.csv",changes)
    save(dest/"transfer.csv",cross)
    save(dest/"risk.csv",risk)
    with (dest/"matched.json").open("x",encoding="utf-8",newline="\n") as h:
        json.dump(studies,h,ensure_ascii=False,indent=2,allow_nan=False)
        h.write("\n")
    print("1396 天基准仓位、逐日波动和三档成本核对通过。")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=ROOT/"outputs")
    parser.add_argument("--out",type=Path,default=ROOT/".cache/audit")
    args=parser.parse_args()
    inspect(args.source,args.out)

