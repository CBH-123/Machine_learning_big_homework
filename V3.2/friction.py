"""滚动组合的成本对照。仅抑制半仓与满仓互转，不推迟空仓、开仓或风控。"""
import argparse
from datetime import datetime
from pathlib import Path
import csv
import json
import numpy as np

from combine import ROOT, load_panel, COMBO, EXPERTS, REFERENCE
from evaluate import report, interval
from strategy import COST
from walk import save


def transition(previous, proposed, forecast):
    # 对 0.5 与 1 的相互切换，若预期单日绝对变动不足 2×0.05%，暂不调仓。
    if previous>0 and proposed>0 and abs(forecast)<=COST:
        return previous
    return proposed


def run(source,out):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("需要空目录")
    out.mkdir(parents=True,exist_ok=True)
    signals,prices=load_panel(source)
    rows=signals[-668:]
    bars=prices[-668:]
    previous=0.
    trace=[]
    with (source/"rolling/decisions.csv").open(encoding="utf-8-sig") as f:
        for order,r in zip(csv.DictReader(f),rows,strict=True):
            if order["date"]!=r["date"] or order["fit_through"]>=r["date"]:
                raise ValueError("滚动组合日期错误")
            proposed=float(order["target"])
            w=transition(previous,proposed,r["blend_open"])
            trace.append(dict(date=r["date"],previous=previous,proposed=proposed,
                              forecast=r["blend_open"],target=w,held_back=int(w!=proposed)))
            r.update(adaptive_target=proposed,buffer_target=w)
            previous=w
    save(out/"decisions.csv",trace)
    stats=report(out,"history",rows,bars,(*EXPERTS,COMBO,"buffer"))
    with (out/"daily.csv").open(encoding="utf-8-sig") as f:
        daily=list(csv.DictReader(f))
    def growth(k):
        return np.diff(np.log([100000.]+[float(r[k+"_equity"]) for r in daily]))
    differences={}
    for k in (REFERENCE,COMBO):
        delta=10000*(growth("buffer")-growth(k))
        differences[k]=dict(mean_bp=float(delta.mean()),ci95_bp=interval(delta))
    (out/"paired.json").write_text(json.dumps(differences,indent=2)+"\n",encoding="utf8",newline="\n")
    for m in stats:
        if m["period"]=="history" or m["strategy"]=="buffer":
            print(m["period"],m["strategy"],*(f"{m[k]:.2%}" for k in ("net","dd","stress_net","stress_dd","high_slip_net")),m["orders"])
    print("改变目标天数",sum(t["held_back"] for t in trace))
    print(differences)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,default=ROOT/"outputs")
    cli.add_argument("--out",type=Path,default=ROOT/".cache"/datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    args=cli.parse_args()
    run(args.source,args.out)

