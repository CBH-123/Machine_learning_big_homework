"""只在预测和行情均保存后评价，不改动任何仓位。"""
import json
import math
import numpy as np

from evaluate import account, summarize, paired, quality, interval
from increment import GROUPS
from policy import BASE, CURRENT, MODULES
from walk import save


def dump(file, value):
    with file.open("x",encoding="utf-8",newline="\n") as handle:
        json.dump(value,handle,ensure_ascii=False,allow_nan=False,indent=2)
        handle.write("\n")


def total(bars, weights):
    return account(bars,weights)[0]["net_return"]


def concentration(bars, rows):
    """逐次将实际改动恢复为 V3，再把边际贡献最大的三次同时恢复。"""
    base = [r["v3_target"] for r in rows]
    positions = [r["v36_target"] for r in rows]
    full = total(bars,positions)
    v3 = total(bars,base)
    changed = []
    impacts = []
    for i, r in enumerate(rows):
        if positions[i]==base[i]:
            continue
        counter = positions.copy()
        counter[i]=base[i]
        without=total(bars,counter)
        gain = (1+full)/(1+without)-1
        impacts.append((gain,i))
        move = bars[i+1]["open"]/bars[i]["open"]-1 if i+1<len(bars) else ""
        changed.append(dict(date=r["date"],kind=r["action"],prior_v3=r["prior_v3"],v3=base[i],
                            v36=positions[i],control=r["control"],mean_delta=r["mean_delta"],
                            activity=r["activity"],options=r["options"],style=r["style"],calendar=r["calendar"],
                            open_to_next=move,net_without=without,marginal=gain))
    records = dict(changes=len(changed), positive=sum(g>1e-10 for g,_ in impacts))
    for n in (1,3):
        counter = positions.copy()
        removed=[]
        for value,i in sorted(impacts,reverse=True)[:n]:
            if value>1e-10:
                counter[i] = base[i]
                removed.append(rows[i]["date"])
        records["excluded_"+str(n)]=removed
        records["net_gap_without_"+str(n)]=total(bars,counter)-v3
    for k in MODULES:
        counter=[base[i] if r["action"]==k else positions[i] for i,r in enumerate(rows)]
        records["count_"+k]=sum(v["kind"]==k for v in changed)
        records["net_without_"+k]=total(bars,counter)
    return records,changed


def describe(folder,part,rows,bars):
    dest = folder/part
    stats,daily = summarize(dest,part,rows,bars,(BASE,CURRENT))
    metrics={x["strategy"]:x for x in stats if x["period"]==part}
    a,b=metrics[CURRENT],metrics[BASE]
    comparison = {k:a[k]-b[k] for k in ("net","dd","stress_net","stress_dd","high_slip_net","orders")}
    print(f"{part}  {len(rows)} 天",flush=True)
    for k,r in metrics.items():
        print(f"{k:5} {r['net']:.2%}  回撤 {r['dd']:.2%}  另加单边 5/10 bp "
              f"{r['stress_net']:.2%} / {r['high_slip_net']:.2%}  {r['orders']} 笔",flush=True)
    paired_stats=paired(daily,BASE,CURRENT)
    dump(dest/"paired.json",paired_stats)
    stress,changes=concentration(bars,rows)
    if changes:
        save(dest/"changes.csv",changes)
    dump(dest/"concentration.json",stress)
    signal_report(dest,rows,bars)
    return dict(difference=comparison, concentration=stress,paired=paired_stats)


def decide_review(studies):
    def better(period):
        d=studies[period]["difference"]
        return (min(d[k] for k in ("net","stress_net","high_slip_net"))>1e-10
                and max(d[k] for k in ("dd","stress_dd"))<=1e-10)
    overall=studies["comparable"]
    tests=dict(annual_wins=sum(studies[p]["difference"]["net"]>1e-10 for p in ("year23","year24","year25"))>=2,
               full_cost_and_dd=better("comparable"),last_cost_and_dd=better("year25"),
               still_ahead_after_three=overall["concentration"]["net_gap_without_3"]>1e-10)
    return dict(checks=tests, historical_candidate=CURRENT if all(tests.values()) else BASE,
                paired_interval_bp=overall["paired"]["interval_bp"],
                note="逐年前推属于历史验证。先前研究已使用过这些年份，不能由此证明未来泛化。")



def signal_report(folder,rows,bars):
    # 末日不查询区间外的下一开盘。对照预测使用同一训练窗和同一开盘标签。
    op=np.array([b["open"] for b in bars])
    truth=op[1:]/op[:-1]-1
    series=lambda k:np.array([r[k] for r in rows[:-1]])
    ctrl=series("control")
    score={}
    for name in ("control",*GROUPS,"mean_delta"):
        delta=series(name) if name!="control" else np.zeros_like(ctrl)
        pred=ctrl+delta
        d=(np.abs(pred-truth)-np.abs(ctrl-truth))*10000
        stats=quality(op[:-1],op[1:],pred)
        stats["mae_change_bp"]=float(d.mean())
        stats["mae_change_ci95_bp"]=interval(d)
        if name!="control":
            stats["control_correlation"]=float(np.corrcoef(ctrl,delta)[0,1])
            stats["error_correlation"]=float(np.corrcoef(truth-ctrl,delta)[0,1])
        score[name]=stats
    dump(folder/"increment.json",score)
