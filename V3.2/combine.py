"""探索性滚动组合。与首次复核分离，只使用先前已经揭晓的信号和开盘价。"""
from collections import defaultdict
from pathlib import Path
import argparse
import csv
from datetime import datetime
import json
import numpy as np

from evaluate import report, interval
from strategy import REFERENCE, OPEN_REF, decide, COST
from model import STEP
from walk import ROOT, save

EXPERTS = (REFERENCE, OPEN_REF, "direct")
COMBO = "adaptive"


def choices(row):
    votes = tuple(decide(row,k) for k in EXPERTS)
    # 原两套策略共同接受的仓位为下限。额外的价格信号也可以提出增仓。
    floor,cap = min(votes[:2]),max(votes)
    group = "|".join(name for name,w in zip(EXPERTS,votes,strict=True) if w==cap) if floor<cap else ""
    return votes,floor,cap,group


def train(rows,opening,dates):
    """组内常数回归。最后可用的信号为 t-2，标签止于 t-1 开盘。"""
    if len(rows)!=len(opening) or len(rows)!=len(dates):
        raise ValueError("训练前缀错位")
    stats = defaultdict(list)
    for i in range(len(rows)-1):
        key = rows[i]["group"]
        if key:
            payoff = opening[i+1]/opening[i]-1.
            stats[key].append(max(-.05,min(.05,payoff)))
    return {key:(len(v),sum(v)/(len(v)+STEP)) for key,v in stats.items()}


def adaptive(signals,bars,output):
    """先写分歧裁决再接受今日行情。训练只见到已经进入历史列表的数据。"""
    if len(signals)!=len(bars):
        raise ValueError("信号与行情长度不一致")
    past,prices,dates,chosen,models = [],[],[],[],[]
    cutoff = None
    with output.open("x",encoding="utf-8-sig",newline="") as f:
        writer = None
        for i,s in enumerate(signals):
            day=s["date"]
            if not s["trained_through"]<=s["last_cn"]<day or not s["us_session"]<day:
                raise ValueError("盘前时钟不合法")
            if dates and dates[-1]!=s["last_cn"]:
                raise ValueError("日期不连续")
            votes,lo,hi,key = choices(s)
            if day>="2023-01-01":
                if len(chosen)%STEP==0:
                    params = train(past,prices,dates)
                    cutoff = dates[-1]
                    models.append(dict(first_prediction=day,last_signal=dates[-2],label_end=cutoff,
                                       past_n=len(dates)-1,coefficients=params))
                n,expected=params.get(key,(0,0.))
                if not key:
                    target,why=lo,"same"
                elif expected>COST:
                    target,why=hi,"high"
                elif expected < -COST:
                    target,why=lo,"low"
                else:
                    target,why=votes[0],"base"
                decision=dict(date=day,last_cn=s["last_cn"],fit_through=cutoff,
                              close_vote=votes[0],open_vote=votes[1],direct_vote=votes[2],
                              floor=lo,cap=hi,group=key,n=n,expected=expected,reason=why,target=target)
                if writer is None:
                    writer=csv.DictWriter(f,list(decision),lineterminator="\n")
                    writer.writeheader()
                writer.writerow(decision)
                f.flush()
                chosen.append(dict(s,adaptive_target=target))
            # 盘前决策完成，才允许取用当日价格。
            bar=bars[i]
            if bar["date"]!=day:
                raise ValueError("交易日期错位")
            dates.append(day)
            prices.append(bar["open"])
            past.append(dict(group=key))
    return chosen,models


def load_panel(source):
    result,bars=[],[]
    for part in ("development","confirmation"):
        with (source/part/"signals.csv").open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                converted={k:row[k] for k in ("date","last_cn","us_session","trained_through")}
                for k in ("gate","volume63","index","sector","rank","etf_z","utility","prev_close",
                          "open_ret","close_ret","blend_close","blend_open"):
                    converted[k]=float(row[k])
                for label in EXPERTS:
                    w=decide(converted,label)
                    if w!=float(row[label+"_target"]):
                        raise ValueError("原始策略与存档不一致")
                    converted[label+"_target"]=w
                result.append(converted)
        with (source/part/"daily.csv").open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                bars.append(dict(date=row["date"],open=float(row["open"]),close=float(row["close"])))
    if ([r["date"] for r in result]!=[b["date"] for b in bars] or len(result)!=1153 or
            result[0]["date"]!="2021-01-04" or result[-1]["date"]!="2025-10-09"
            or not all(r["date"]<="2025-10-09" for r in result)):
        raise ValueError("仅支持规定的历史区间")
    return result,bars


def run(source,out):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("请使用空目录")
    out.mkdir(exist_ok=True,parents=True)
    rows,bars=load_panel(source)
    chosen,fits=adaptive(rows,bars,out/"decisions.csv")
    if len(chosen)!=668:
        raise ValueError("缺少历史预测")
    (out/"fits.json").write_text(json.dumps(fits,indent=2)+"\n",encoding="utf-8",newline="\n")
    stats = report(out,"rolling",chosen,bars[-len(chosen):],(*EXPERTS,COMBO))
    with (out/"daily.csv").open(encoding="utf-8-sig") as f:
        table=list(csv.DictReader(f))
    gains={}
    for label in (*EXPERTS,COMBO):
        gains[label]=np.diff(np.log([100000.]+[float(r[label+"_equity"]) for r in table]))
    diff=gains[COMBO]-gains[REFERENCE]
    proof=dict(first=chosen[0]["date"],last=chosen[-1]["date"],n=len(chosen),
               changed=sum(s["adaptive_target"]!=s[REFERENCE+"_target"] for s in chosen),
               mean_daily_log_difference_bp=float(diff.mean()*10000),ci95_bp=interval(diff*10000))
    (out/"paired.json").write_text(json.dumps(proof,indent=2)+"\n",encoding="utf-8",newline="\n")
    for r in stats:
        if r["period"]=="rolling" or r["strategy"]==COMBO:
            print(r["period"],r["strategy"],*(f"{r[k]:.2%}" for k in ("net","dd","stress_net","stress_dd")),r["orders"])
    print(proof)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=ROOT/"outputs")
    p.add_argument("--out",type=Path,default=ROOT/".cache"/datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    args=p.parse_args()
    run(args.source,args.out)

