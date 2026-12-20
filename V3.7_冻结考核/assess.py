"""V3.7 只读接入。历史排练和锁定不打开考核输入。正式命令只能建立一个考核目录。"""
import argparse
from collections import deque, Counter
from contextlib import ExitStack
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
REPO=HERE.parent/"Machine_learning_big_homework"
HIST=REPO/"V3.7"
V3=REPO/"十二月十九号 V3版本"
MANIFEST="83fbe82a1d149171f8674254a25b68f3b8caa2788d104006379b32351a7e5d03"
RULE_HASH="ece8f04ade1816312f3e34032b323761275fdd75f7ffa39431f55b8fb5a201f1"
CUTOFF,FIRST,END="2025-10-09","2025-10-10","2026-10-23"
KEY="stable"
SESSION=HERE/"result"
LOCK=HERE/"protocol.json"
NAMES=("index","china","us","world")
SOURCE="data/auxiliary/locked_walk/exam/"

sys.path.insert(0,str(HIST))
import numpy as np
from threadpoolctl import threadpool_limits
import evaluate, increment, model, sizing, walk, world, policy


def check(ok,why):
    if not ok:
        raise ValueError(why)


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def stamp():
    return datetime.now(timezone.utc).isoformat()


def store(file,record):
    with file.open("x",encoding="utf-8",newline="\n") as fp:
        json.dump(record,fp,indent=2,ensure_ascii=False,allow_nan=False)
        fp.write("\n")


def table(file):
    with file.open(encoding="utf-8-sig",newline="") as fp:
        return list(csv.DictReader(fp))


def hashes(file):
    return {n:h for h,n in (line.split("  ",1) for line in file.read_text("utf-8-sig").splitlines())}


def protocol():
    check(digest(HIST/"SHA256SUMS.txt")==MANIFEST,"历史包校验清单改变")
    files=hashes(HIST/"SHA256SUMS.txt")
    for name,h in files.items():
        path=(HIST/name).resolve()
        check(path.is_relative_to(HIST) and digest(path)==h,name)
    check(digest(HIST/"frozen.json")==RULE_HASH,"冻结记录不一致")
    dev=json.loads((HIST/"frozen.json").read_text("utf-8"))
    check(dev["rule"]==KEY and all(files[f]==h for f,h in dev["source"].items()),"规则或源码不一致")
    for m in (evaluate,increment,model,sizing,walk,world,policy):
        check(Path(m.__file__).resolve().parent==HIST,m.__name__)
    check(model.STEP==increment.STEP==20 and model.N==increment.WINDOW==1260,"训练协议不同")
    check(evaluate.CAPITAL==100000. and evaluate.FEE==.0005,"账户协议不同")
    # 固定 V3.7 最后一组已生效的风控指标。只使用原 V3 目录登记的四个输入文件摘要。
    active=[r for r in table(HIST/"outputs/year25/screens.csv") if r["omit"]=="full"]
    check(len(active)==1 and active[0]["last_input"]<FIRST,"海外指标锁定错误")
    old_manifest=V3/"SHA256SUMS.txt"
    check(digest(old_manifest)=="7458746907f3dd0882cb5594c06a5d764e0d68e23d2ff111713f6ca117eb5c09","行情登记清单改变")
    registered=hashes(old_manifest)
    return dict(version="V3.7",rule=KEY,training_through=CUTOFF,first=FIRST,last=END,sessions=252,
                source=dev["source"],snapshot=MANIFEST,v37_lock=RULE_HASH,history_files=len(files),
                forecast_time="09:00 Asia/Shanghai",fee_per_side=evaluate.FEE,capital=evaluate.CAPITAL,
                slippage=0.,initial_weight=0.,initial_fit_session=1,step=model.STEP,window=model.N,
                refit="首日只用考核前历史。此后每 20 日只按已公布的历史样本重估权重，不选模型、不改特征或超参数。",
                risk=active[0],exam_files={n:registered[SOURCE+n+".csv"] for n in NAMES},
                runner=digest(Path(__file__)),ledger_checker=digest(HERE/"check_result.py"))


class State(sizing.Engine):
    """从原包的历史流恢复状态，不修改任何 V3.7 文件。"""
    def __init__(self,locked):
        super().__init__()
        self.screen=world.Screen()
        self.picks=locked["risk"]["indicators"].split("|")
        self.positions=None

    def before(self,past,vec,us,global_quote,day,pred):
        self.past=past
        z=self.screen.observe(day,global_quote)
        if self.positions is None:
            self.positions=[self.screen.names.index(s) for s in self.picks]
        signed=np.stack((z,-z),axis=1).ravel()
        self.shock=float(max(signed[self.positions]))
        super().before(past,vec,us,global_quote,day,pred)

    def warm(self,through):
        with TemporaryDirectory() as tmp:
            history=walk.stream(Path(tmp),{k:(KEY,) for k in walk.LIMITS},sizing.decide,
                                through=through,engine=self)
            count=0
            for part,rows,_ in history:
                reference=table(HIST/"outputs"/part/"signals.csv")
                for a,b in zip(rows,reference,strict=True):
                    check(a["date"]==b["date"] and a["stable_target"]==float(b["stable_target"]),a["date"])
                    for key in ("p_score","etf","sigma20","sigma126","shock"):
                        check(abs(a[key]-float(b[key]))<1e-9,(a["date"],key))
                    count+=1
        self.memory=deque((r["etf"] for r in rows[-126:]),maxlen=126)
        check(len(self.memory)==126 and self.last_cn==self.past.days[-1]==rows[-1]["date"],"历史未接上")
        if through=="year25":
            check(self.last_cn==CUTOFF and count==1396 and abs(rows[-1]["shock"]-self.shock)<1e-10,
                  "历史状态不符")
        # 课程账户起点是空仓。两组模型都在新账户首日用截至前一日的样本开始 20 日更新时钟。
        self.step=0
        self.previous=False
        self.log.clear()
        return count


def feeds(stack,paths,expected,state):
    # 每个文件读一次并先核验字节。Tape 只提前读取下一条记录的日期。
    files={}
    for k in NAMES:
        raw=paths[k].read_bytes()
        check(hashlib.sha256(raw).hexdigest()==expected[k],"输入校验失败 "+k)
        f=stack.enter_context(io.TextIOWrapper(io.BytesIO(raw),encoding="utf-8-sig",newline=""))
        prior={"us":state.past.last_us,"world":state.screen.previous}.get(k)
        files[k]=walk.Tape(f,prior)
    return [files[k] for k in NAMES]


def forward(state,dest,paths,hashes_in,first,last,n):
    past=state.past
    signals,bars,log=[],[],[]
    previous=False
    with ExitStack() as stack,threadpool_limits(1):
        index,cn,us,foreign=feeds(stack,paths,hashes_in,state)
        f=stack.enter_context((dest/"signals.csv").open("x",encoding="utf-8-sig",newline=""))
        writer=None
        check(index.day==first and past.days[-1]<first,"起始日错误")
        while index.day:
            day=index.day
            j=len(signals)
            check(past.days[-1]<day<=last and cn.day==day and j<n,"境内日历错位")
            if not signals or day[:4]!=signals[-1]["date"][:4]:
                previous=False
                state.open_year(day)
            if j%model.STEP==0:
                fitted=model.fit(past,day)
            vec=past.before(day,us.before(day))
            overseas=foreign.before(day)
            pred=fitted.predict(vec)
            state.before(past,vec,us.last,overseas,day,pred)
            check(math.isfinite(state.shock),"海外风险输入不完整")
            z=float(model.scale_window([*state.memory,pred["etf"]]))
            row=walk.forecast(past,fitted,vec,day,pred,z)
            row.update(shock=state.shock,was_v3_long=int(previous))
            row.update(state.signals(row))
            target=sizing.decide(row,KEY)
            check(target in (0.,.5,.75,1.),"非法档位")
            fit=state.log[-1]
            if j%model.STEP==0:
                check(fit["last_signal"]==fitted.trace["open_last_signal"]==past.days[-2] and
                      fit["label_end"]==fitted.trace["open_label_end"]==past.days[-1] and
                      fit["first_prediction"]==day,"重训截止日错位")
                log.append(dict(session=j+1,**fitted.trace,increment_n=fit["n"],
                                increment_last_signal=fit["last_signal"],increment_label_end=fit["label_end"]))
            check(row["trained_through"]==row["increment_through"]<=row["last_cn"]==row["volume_date"]<day
                  and row["assumed_us_bjt"]<row["decision_bjt"],day)
            previous=bool(policy.original(row))
            keep=("date","decision_bjt","last_cn","us_session","assumed_us_bjt","trained_through",
                  "increment_through","volume_date","prev_close","close_ret","control","calendar",
                  "p_score","sigma20","sigma126","shock","eligible")
            item=dict(session=j+1,batch=len(log),**{k:row[k] for k in keep},target=target)
            if writer is None:
                writer=csv.DictWriter(f,list(item),lineterminator="\n")
                writer.writeheader()
            writer.writerow(item)
            f.flush()
            signals.append(item)
            state.memory.append(pred["etf"])
            # 预测和目标已经落盘。此时才向模型释放当日境内价格。
            quote,broad=index.take(),cn.take()
            past.reveal(quote,broad,vec)
            state.after(broad)
            bars.append(dict(date=day,open=float(quote["open"]),close=float(quote["close"])))
        check(not(cn.day or us.day or foreign.day) and len(signals)==n and bars[-1]["date"]==last,
              "考核日历不完整")
        check(len(log)==len(state.log)==math.ceil(n/20),"训练时钟异常")
    walk.save(dest/"fits.csv",log)
    return signals,bars


def score(dest,signals,bars):
    targets=[r["target"] for r in signals]
    info,curve,orders=evaluate.account(bars,targets)
    daily=[b|r for b,r in zip(bars,curve,strict=True)]
    walk.save(dest/"daily.csv",daily)
    walk.save(dest/"orders.csv",orders)
    # 仅用首开和末收计算指数的同费率参考收益，不运行其他策略。
    reference=bars[-1]["close"]/bars[0]["open"]*(1-evaluate.FEE)/(1+evaluate.FEE)-1.
    trough=max(range(len(curve)),key=lambda i:curve[i]["drawdown"])
    peak=max([("start",evaluate.CAPITAL)]+[(r["date"],r["equity"]) for r in curve[:trough+1]],key=lambda t:t[1])
    actual=np.array([b["open"] for b in bars])
    change=actual[1:]/actual[:-1]-1
    forecast=np.array([s["p_score"] for s in signals[:-1]])
    cl=np.array([b["close"] for b in bars])
    cr=np.array([s["close_ret"] for s in signals])
    prev=np.array([s["prev_close"] for s in signals])
    check(np.array_equal(cl[:-1],prev[1:]),"昨收不符")
    return dict(**info,first=signals[0]["date"],last=signals[-1]["date"],initial_capital=evaluate.CAPITAL,
                profit=info["final_equity"]-evaluate.CAPITAL,benchmark_net=reference,
                excess=info["net_return"]-reference,peak=peak[0],trough=curve[trough]["date"],
                fit_count=signals[-1]["batch"],target_counts=dict(Counter(map(str,targets))),
                next_open_cases=len(change),next_open_hits=int(sum(np.sign(change)==np.sign(forecast))),
                next_open_mae=float(np.abs(actual[1:]-actual[:-1]*(1+forecast)).mean()),
                close_hits=int(sum(np.sign(cr)==np.sign(cl-prev))),
                close_mae=float(np.abs(cl-prev*(1+cr)).mean()))


def freeze():
    check(not LOCK.exists() and not SESSION.exists(),"本次评测已经锁定")
    spec=protocol()
    # 仅用考核前的最后一个分区检查接入、日历、批次和对账。排练不输出任何收益结果。
    state=State(spec)
    state.warm("year24")
    paths=walk.checked("year25")
    with TemporaryDirectory() as work:
        temp=Path(work)
        rows,prices=forward(state,temp,paths,{k:digest(p) for k,p in paths.items()},
                            "2025-01-02","2025-10-09",184)
        for x,y in zip(rows,table(HIST/"outputs/year25/signals.csv"),strict=True):
            check(x["date"]==y["date"] and abs(x["shock"]-float(y["shock"]))<1e-9,"海外风控接入不一致")
        metrics=score(temp,rows,prices)
        from check_result import audit
        audit(temp,metrics)
    check(spec==protocol(),"预检期间源码变更")
    store(LOCK,dict(created_utc=stamp(),protocol=spec))
    print("仅考核前历史的 184 日接入检查通过，已封存规则。",digest(LOCK))


def assess():
    locked=json.loads(LOCK.read_text("utf-8"))["protocol"]
    signature=digest(LOCK)
    check(not SESSION.exists(),"已有一次考核记录，拒绝重跑")
    check(locked==protocol(),"锁定输入已改变")
    state=State(locked)
    count=state.warm("year25")
    check(protocol()==locked and digest(LOCK)==signature,"历史复核后锁不一致")
    # 排他建立目录，首次打开考试输入前保留协议摘要。失败也不允许重复启动。
    SESSION.mkdir(exist_ok=False)
    store(SESSION/"started.json",dict(utc=stamp(),lock_sha256=signature,history_signals=count))
    paths={k:V3/SOURCE/(k+".csv") for k in NAMES}
    signals,bars=forward(state,SESSION,paths,locked["exam_files"],FIRST,END,252)
    summary=score(SESSION,signals,bars)
    check(protocol()==locked and digest(LOCK)==signature,"考核中锁定状态发生变化")
    store(SESSION/"summary.json",dict(version="V3.7",rule=KEY,protocol_sha256=signature,
            completed_utc=stamp(),**summary))
    files=[SESSION/f for f in ("signals.csv","fits.csv","daily.csv","orders.csv","started.json","summary.json")]
    store(SESSION/"hashes.json",{p.name:digest(p) for p in files})
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","assess"))
    args=p.parse_args()
    (freeze if args.action=="freeze" else assess)()

