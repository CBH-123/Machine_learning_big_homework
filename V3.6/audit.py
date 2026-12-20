"""仅从冻结的历史输出核对仓位和收益。独立按开盘前市值与调仓成本计价。"""
import argparse
import csv
from pathlib import Path
import json
from hashlib import sha256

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


# V3.5 历史副本三个分区的 V3 日期与目标仓位，两列用逗号分隔，各行以 LF 结尾。
REFERENCE = "b0b18172e51efbcc3d9ef0ea6645f8f73a94ab2d46904c5772b4900f301aa6e3"


def verify_inputs(rows):
    digest = sha256()
    for i,r in enumerate(rows):
        day = r["date"]
        check(r["trained_through"]<=r["last_cn"]==r["volume_date"]<day,day)
        check(r["increment_through"]<=r["last_cn"] and r["us_session"]<day,day)
        check(r["assumed_us_bjt"]<r["decision_bjt"],day)
        def number(k):
            return float(r[k])
        # 独立按已记录的基础预测恢复 V3 和第二轮规则。
        triggers = ((number("close_ret")>.0015 and number("utility")>.5)
                    or number("index")<-.01 or number("sector")<-1
                    or number("rank")>.75 or number("etf_z")>1.5)
        approved = number("gate")>-.003 and number("volume63")>=-1.5 and number("shock")<=1.5
        v3 = float(approved and triggers)
        prev = i>0 and rows[i-1]["date"][:4]==day[:4] and float(rows[i-1]["v3_target"])==1.
        possible = approved and prev and not triggers
        pred = number("control")+number("calendar")
        check(v3==number("v3_target") and int(possible)==int(r["eligible"]),day)
        check(pred==number("predicted_return") and int(prev)==int(r["was_v3_long"]),day)
        check(v3+.5*(possible and pred>0)==number("v36_target"),day)
        check(v3+.5*possible==number("always_target"),day)
        check(v3+.5*(possible and number("control")>0)==number("control_target"),day)
        digest.update(f"{day},{v3}\n".encode("ascii"))
    check(digest.hexdigest()==REFERENCE,"与旧版 V3 历史基线不符")


def reconcile(path,period,signals):
    daily = read(path/"daily.csv")
    metrics = [m for m in read(path/"metrics.csv") if m["period"]==period]
    check([r["date"] for r in signals]==[d["date"] for d in daily],period)
    names = [m["strategy"] for m in metrics]
    weights = np.array([[float(d[k+"_target"]) for d in daily] for k in names])
    for k,w in zip(names,weights,strict=True):
        expected = [1. if k=="hold" else float(r[k+"_target"]) for r in signals]
        check(np.array_equal(w,expected),k)
    for prefix,slip in (("",0.),("stress_",.0005),("high_slip_",.001)):
        ret,dd,ledger = simulate(daily,weights,slip,trace=not slip)
        for j,m in enumerate(metrics):
            check(abs(ret[j]-float(m[prefix+"net"]))<1e-10,(period,m["strategy"],slip))
            check(abs(dd[j]-float(m[prefix+"dd"]))<1e-10,(period,m["strategy"],slip))
            if not slip:
                check(np.allclose(ledger[:,j],[float(r[names[j]+"_equity"]) for r in daily],
                                  atol=1e-6,rtol=1e-12),names[j])
    return daily


def random_reference(rows,daily,adjust,seed):
    """只打乱延持日期。在同一年度内匹配次数，可同时固定原控制模型的预测方向。"""
    strata = {}
    for i,r in enumerate(rows):
        if int(r["eligible"]):
            group = (r["date"][:4],adjust and float(r["control"])>0)
            strata.setdefault(group,[]).append(i)
    orig = np.array([float(r["v36_target"]) for r in rows])
    trials = np.broadcast_to(orig,(RUNS,len(rows))).copy()
    rng = np.random.default_rng(seed)
    for ix in strata.values():
        orders = np.argsort(rng.random((RUNS,len(ix))),axis=1)
        trials[:,ix] = orig[ix][orders]
    realized = float(simulate(daily,orig[None,:])[0][0])
    ret,dd,_ = simulate(daily,trials)
    return dict(observed=realized,runs=RUNS,eligible=sum(map(len,strata.values())),
                changes=int((orig==.5).sum()),net_quantiles=np.quantile(ret,[.025,.50,.975]).tolist(),
                fraction_at_least=float((ret>=realized-1e-10).mean()),median_dd=float(np.median(dd)))


def impact(rows,daily,label):
    """对照组与 V3.6 只相差一处时的复算，再同时撤销边际贡献最大的三处。"""
    choices = np.array([float(r["v36_target"]) for r in rows])
    base = np.array([float(r[label+"_target"]) for r in rows])
    which = np.flatnonzero(choices!=base)
    paths = np.broadcast_to(choices,(len(which)+2,len(rows))).copy()
    paths[1] = base
    paths[np.arange(len(which))+2,which] = base[which]
    ret,_,_ = simulate(daily,paths)
    ix = np.argsort(ret[2:])
    good = [which[j] for j in ix if ret[j+2]<ret[0]-1e-10]
    omit = np.stack((choices,choices))
    for w,n in zip(omit,(1,3)):
        w[good[:n]] = base[good[:n]]
    excluded = simulate(daily,omit)[0]
    return dict(baseline=label,changed=len(which),helpful=len(good),net_gap=float(ret[0]-ret[1]),
                net_gap_ex_one=float(excluded[0]-ret[1]),net_gap_ex_three=float(excluded[1]-ret[1]),
                top_dates="|".join(rows[i]["date"] for i in good[:3]))


def main(source,out):
    # 本程序只能看生成后的历史结果，不返回任何参数给预测程序。
    grouped = {k:read(source/k/"signals.csv") for k in YEARS}
    grouped["comparable"] = [r for k in YEARS for r in grouped[k]]
    verify_inputs(grouped["comparable"])
    out.mkdir(parents=True,exist_ok=True)
    changes,randomized,calibration = [],{},[]
    for j,(key,rows) in enumerate(grouped.items()):
        daily = reconcile(source/key,key,rows)
        for baseline in ("v3","control"):
            summary = impact(rows,daily,baseline)
            if baseline=="v3":
                ref = json.loads((source/key/"concentration.json").read_text("utf-8"))
                check(abs(summary["net_gap_ex_three"]-ref["net_gap_without_3"])<1e-10,key)
            changes.append(dict(period=key,**summary))
        randomized[key] = {k:random_reference(rows,daily,match,350+j*2+int(match))
                           for k,match in (("year",False),("year_and_control",True))}
        op = np.array([float(d["open"]) for d in daily])
        actual = op[1:]/op[:-1]-1
        for scope in ("all","eligible"):
            take = np.array([scope=="all" or int(r["eligible"])==1 for r in rows[:-1]])
            for name in ("control","predicted_return"):
                pred = np.array([float(r[name]) for r in rows[:-1]])
                errors = np.abs(pred-actual)
                if scope=="all":
                    known = json.loads((source/key/"increment.json").read_text("utf-8"))
                    ref = known["calendar" if name=="predicted_return" else "control"]
                    check(abs(errors.mean()*10000-ref["return_mae_bp"])<1e-8,key)
                calibration.append(dict(period=key,scope=scope,model=name,n=int(take.sum()),
                                    accuracy=float((np.sign(pred[take])==np.sign(actual[take])).mean()),
                                    mae_bp=float(errors[take].mean()*10000)))
    save(out/"impacts.csv",changes)
    save(out/"forecasts.csv",calibration)
    with (out/"matched.json").open("x",encoding="utf-8",newline="\n") as f:
        json.dump(randomized,f,indent=2,allow_nan=False)
        f.write("\n")
    print("668 个历史交易日的 V3 基线、V3.6 规则、逐日净值及三档成本均已独立核对。")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=ROOT/"outputs")
    parser.add_argument("--out",type=Path,default=ROOT/".cache/audit")
    args = parser.parse_args()
    main(args.source,args.out)

