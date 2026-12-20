"""V3.3 只做历史研究。默认截止 2024 年末，--review 先校验开发锁，再复核 2025 年截至 10 月 9 日。"""
import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path

from walk import ROOT, save, stream
from policy import BASE, CANDIDATES, ALL, FIRST, SECOND, JOINT, decide
from evaluate import summarize, paired


def write(p, data):
    with p.open("x",encoding="utf-8",newline="\n") as f:
        json.dump(data,f,ensure_ascii=False,allow_nan=False,indent=2)
        f.write("\n")


def source_hash():
    return {p:sha256((ROOT/p).read_bytes()).hexdigest() for p in
            ("model.py","walk.py","world.py","policy.py","evaluate.py","run.py","tcn_core.py","rebuild_tcn.py")}


def compare(metrics, period, name):
    table={r["strategy"]:r for r in metrics if r["period"]==period}
    return {k:table[name][k]-table[BASE][k] for k in ("net","dd","stress_net","stress_dd","high_slip_net")}


def nomination(metrics,daily):
    years=("2022","2023","2024")
    ranking=[]
    for name in CANDIDATES:
        diff=compare(metrics,"development",name)
        year=[compare(metrics,y,name) for y in years]
        ex_one=paired(daily,BASE,name)["relative_ex_best_day"]
        ok=(all(d["net"]>0 and d["stress_net"]>0 for d in year) and
            diff["dd"]<=1e-10 and diff["stress_dd"]<=1e-10 and
            min(diff["net"],diff["stress_net"],diff["high_slip_net"],ex_one)>0)
        ranking.append(dict(strategy=name,qualified=int(ok),**diff,relative_ex_best_day=ex_one,
                            worst_year_gain=min(d["stress_net"] for d in year),
                            **{f"gain_{y}":d["net"] for y,d in zip(years,year,strict=True)}))
    # 支持度保护仅限制新增敞口。开发表现相同时，优先多一道风险检查的版本。
    ranking.sort(key=lambda v:(-v["qualified"],-v["worst_year_gain"],-v["stress_net"],
                               v["strategy"]!="stable_carry_sector",v["strategy"]))
    return ranking[0]["strategy"] if ranking[0]["qualified"] else None,ranking


def review_pass(d):
    return (min(d["net"],d["stress_net"],d["high_slip_net"])>0 and
            d["dd"]<=1e-10 and d["stress_dd"]<=1e-10)


def describe(folder,part,rows,bars,names):
    root=folder/part
    metrics,daily=summarize(root,part,rows,bars,names)
    print(f"{part}  {rows[0]['date']} 到 {rows[-1]['date']}  {len(rows)} 天")
    for r in metrics:
        if r["period"]==part:
            print(f"{r['strategy']:22} 净收益 {r['net']:+.2%}  回撤 {r['dd']:.2%}  "
                  f"额外单边 5bp 收益 {r['stress_net']:+.2%}  10bp 收益 {r['high_slip_net']:+.2%}")
    return metrics,daily


def details(folder,part,name,rows,daily):
    proof=paired(daily,BASE,name)
    changes=[]
    for r in rows:
        initial=r[BASE+"_target"]
        new=r[name+"_target"]
        if initial!=new:
            changes.append(dict(date=r["date"],v3=initial,v33=new,reasons=r["reasons"],
                                blend_open=r["blend_open"],gate=r["gate"],shock=r["shock"],
                                veto_share=r["veto_share"],was_v3_long=r["was_v3_long"]))
    proof["reduced"]=sum(q["v33"]<q["v3"] for q in changes)
    proof["extended"]=sum(q["v33"]>q["v3"] for q in changes)
    if changes:
        save(folder/part/"changes.csv",changes)
    write(folder/part/"paired.json",proof)


def run(folder,review=False,lock=None):
    folder=Path(folder)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError("请提供新目录，已有结果将保留")
    source=source_hash()
    plans={"development":ALL}
    stages=stream(folder,plans,decide,review=review)
    part,dev,prices=next(stages)
    metrics,daily=describe(folder,part,dev,prices,ALL)
    winner,ranking=nomination(metrics,daily)
    save(folder/"ranking.csv",ranking)
    record=dict(baseline=BASE,development_end=dev[-1]["date"],winner=winner,
                candidates=[FIRST,SECOND,JOINT],source=source,
                promotion="higher net at 0/5/10bp extra slippage, no higher drawdown at 0/5bp",
                inputs=[line for line in (ROOT/"inputs.sha256").read_text("ascii").splitlines() if "/development/" in line])
    write(folder/"frozen.json",record)
    if not winner:
        print("没有方案满足开发条件")
        return
    print("提名",winner,flush=True)
    details(folder,part,winner,dev,daily)
    if not review:
        return
    if not lock or Path(lock).read_bytes()!=(folder/"frozen.json").read_bytes() or source!=source_hash():
        raise ValueError("缺少预先锁定的记录或记录与当前代码、输入、提名不符，未打开复核分区")
    names=(BASE,winner)
    plans["review"]=names
    part,tail,newbars=next(stages)
    metrics,daily=describe(folder,part,tail,newbars,names)
    details(folder,part,winner,tail,daily)
    d=compare(metrics,part,winner)
    ok=review_pass(d)
    write(folder/"decision.json",dict(candidate=winner,review_passed=ok,review_differences=d,
                                       recommended=winner if ok else BASE))
    print("历史复核通过" if ok else "未通过历史复核，保留 V3")
    # 以下两段含开发数据，只作回顾，不影响上一行决定。
    for group,first in (("all_history","2022"),("comparable","2023")):
        series=dev+tail
        start=next(i for i,r in enumerate(series) if r["date"].startswith(first))
        rows=series[start:]
        _,daily=describe(folder,group,rows,(prices+newbars)[start:],names)
        details(folder,group,winner,rows,daily)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT/".cache"/datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    p.add_argument("--review",action="store_true",help="先复制开发结果并核对锁，再打开历史复核段")
    p.add_argument("--lock",type=Path,default=ROOT/"development_lock.json")
    args=p.parse_args()
    print("输出目录",args.out)
    run(args.out,args.review,args.lock)

