"""V3.6。默认开发截止 2022 年底，--through year25 在锁定检查后逐年回放考核前的历史。"""
import argparse
from datetime import datetime
from hashlib import sha256
from pathlib import Path

from guard import Guard
from policy import BASE,CURRENT,decide
from report import dump,describe,decide_review,signal_report
from research import explore
from walk import ROOT, LIMITS, save, stream

CORE = ("run.py","model.py","world.py","walk.py","increment.py","policy.py","guard.py",
        "evaluate.py","report.py","research.py","inputs.sha256","tcn_core.py","tcn_train.py","rebuild_tcn.py")


def source():
    return {k:sha256((ROOT/k).read_bytes()).hexdigest() for k in CORE}


def locked(day,rows,before):
    return dict(development_end=day,selection=CURRENT,baseline=BASE,source=before,
                earliest_comparison="2023-01-03",
                selection_rule="two annual wins, better cumulative and latest net at 0/5/10bp, no worse drawdown at 0/5bp in either, positive overall excluding three best changes",
                design="Annual caps based on three preceding years. Lighten a continued position only with two negative signals. Participate above 5/10 bp incremental forecast. Preserve all V3 vetoes.",
                proposed=[(x["date"],x["proposed_change"]) for x in rows if x["proposed_change"]])


def run(dest,through="early",lock=None):
    if through not in LIMITS:
        raise ValueError("仅允许已登记的考核前历史")
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError("请指定空目录，已有实验将保留")
    before=source()
    plans={k:((BASE,) if k=="early" else (BASE,CURRENT)) for k in LIMITS}
    strategy=Guard()
    history=stream(dest,plans,decide,through=through,engine=strategy)
    part,rows,prices=next(history)
    explore(dest,rows,prices)
    signal_report(dest/"early",rows,prices)
    save(dest/"early/increment_fits.csv",strategy.log)
    cursor=len(strategy.log)
    dump(dest/"frozen.json",locked(rows[-1]["date"],rows,before))
    if through=="early":
        print("开发截止",rows[-1]["date"],"。仅生成早期试验和锁定记录。",flush=True)
        return
    if not lock or (dest/"frozen.json").read_bytes()!=lock.read_bytes() or before!=source():
        raise ValueError("锁定记录与源码、早期输入或开发仓位不一致，未读取后续分区")
    signals,bars,studies=[],[],{}
    for part,rows,prices in history:
        save(dest/part/"increment_fits.csv",strategy.log[cursor:])
        cursor=len(strategy.log)
        save(dest/part/"limits.csv",strategy.checks[-2:])
        studies[part]=describe(dest,part,rows,prices)
        signals.extend(rows)
        bars.extend(prices)
    save(dest/"annual_checks.csv",strategy.checks)
    if through=="year25":
        studies["comparable"]=describe(dest,"comparable",signals,bars)
        result=decide_review(studies)
        dump(dest/"decision.json",result)
        print("按预设条件保留",result["historical_candidate"])
    dump(dest/"summary.json",studies)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT/".cache"/datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    p.add_argument("--through",choices=list(LIMITS),default="early")
    p.add_argument("--lock",type=Path,default=ROOT/"development_lock.json")
    args=p.parse_args()
    print("输出目录",args.out)
    run(args.out,args.through,args.lock)

