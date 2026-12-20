"""按日释放价格。只在盘前预测和仓位全部写出后，读取当日境内日线。"""
from collections import deque
from contextlib import ExitStack
import csv
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
from hashlib import sha256
from world import Screen

from threadpoolctl import threadpool_limits
import model
from policy import original, triggers, veto

import numpy as np

ROOT = Path(__file__).resolve().parent
CN, NY = ZoneInfo("Asia/Shanghai"), ZoneInfo("America/New_York")

class Tape:
    """只提前取下一行的年月日。盘前不能用境内价格。"""
    def __init__(self, stream, prior=None):
        self.stream = stream
        self.cols = next(csv.reader([stream.readline()]))
        self.day = stream.read(10)
        self.last = prior

    def take(self):
        if not self.day or (self.last and self.day <= self.last["date"]):
            raise ValueError("行情缺失或日期没有前进")
        row = next(csv.reader([self.day+self.stream.readline()]))
        self.last = dict(zip(self.cols, row, strict=True))
        self.day = self.stream.read(10)
        return self.last

    def before(self, day):
        while self.day and self.day < day:
            self.take()
        if self.last is None or self.last["date"] >= day:
            raise ValueError("不能使用今天的美股日线")
        return self.last


def save(file, rows):
    with file.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

LIMITS = {
    "early": ("2020-01-02", "2022-12-30", "2022-12-29", 728),
    "year23": ("2023-01-03", "2023-12-29", "2023-12-28", 242),
    "year24": ("2024-01-02", "2024-12-31", "2024-12-30", 242),
    "year25": ("2025-01-02", "2025-10-09", "2025-10-08", 184),
}


def checked(part):
    if part not in LIMITS:
        raise ValueError("只接受历史分段")
    if sha256((ROOT/"inputs.sha256").read_bytes()).hexdigest() != "fd674e3f3586d67d328f639fa52caecbea5f5c1fc0355f3df1887883b014853d":
        raise ValueError("历史输入清单与已隔离的来源不一致")
    hashes = {n:h for h,n in (l.split("  ",1) for l in (ROOT/"inputs.sha256").read_text("ascii").splitlines())}
    files = {}
    for name in ("index","us","china","world") + (("tcn",) if part!="year25" else ()):
        key=f"data/{part}/{name}.csv"
        p=ROOT/key
        if sha256(p.read_bytes()).hexdigest()!=hashes[key]:
            raise ValueError(f"输入已改变 {key}")
        files[name]=p
    return files


def history_vote(current, pred, mean):
    # 与原 V3 的 mean-10bp-style-v0-off 参考仓位相同，仅供次年海外筛选。
    active = ((mean>.001 and pred["utility"]>.5) or current["index"]<-.01
              or current["sector"] < -1 or current["style"]>1)
    return bool(active and pred["gate"]>-.003)


def forecast(past, fitted, vector, day, scores, etf_z):
    local=past.days[-1]
    us=past.last_us["date"]
    known=datetime.fromisoformat(us+" 18:00").replace(tzinfo=NY).astimezone(CN)
    if not (fitted.trace["trained_through"]<=local<day and us<day
            and known<datetime.fromisoformat(day+" 09:00").replace(tzinfo=CN)):
        raise ValueError("数据尚不可用")
    extra=fitted.enhanced(vector)
    return dict(date=day, decision_bjt=day+" 09:00",last_cn=local,us_session=us,
                assumed_us_bjt=known.strftime("%Y-%m-%d %H:%M"),
                trained_through=fitted.trace["trained_through"],prev_close=past.cn[-1][3],
                **scores,etf_z=etf_z,**{k:vector[k] for k in ("rank","index","sector","volume63")},
                **extra,blend_open=(extra["multi_open"]+scores["open_ret"])/2,
                blend_close=(extra["multi_close"]+scores["close_ret"])/2)


def stream(dest,policies,decide, *, through="early", engine=None):
    past,screen=model.History(),Screen()
    memory=deque(maxlen=126)
    valid_count=0
    for part in list(LIMITS)[:list(LIMITS).index(through)+1]:
        first,end,us_end,n=LIMITS[part]
        sources=checked(part)
        folder=dest/part
        folder.mkdir(parents=True,exist_ok=True)
        rows,prices,log,refs=[],[],[],[]
        year_start=0
        prior_v3 = False
        rank_start=len(screen.ranks)
        with ExitStack() as stack,threadpool_limits(1):
            def feed(key,last=None):
                f=stack.enter_context(sources[key].open(encoding="utf-8-sig",newline=""))
                return Tape(f,last)
            index,cn=feed("index"),feed("china")
            us,world=feed("us",past.last_us),feed("world",screen.previous)
            tcn=feed("tcn") if part!="year25" else None
            sink=stack.enter_context((folder/"signals.csv").open("x",encoding="utf-8-sig",newline=""))
            writer=None
            while index.day:
                day=index.day
                if day>end or (part!="early" and day<first):
                    raise ValueError("历史分段越界")
                if day<"2018-01-01":
                    if us.last is not None or us.day<day:
                        vec=past.before(day,us.before(day))
                    else:
                        vec={"x":model.candle(past.cn)} if len(past.cn)>=61 else None
                    past.reveal(index.take(),None,vec)
                    continue
                if day!=cn.day:
                    raise ValueError("国内日历错位")
                if day>=first and screen.locked_year!=day[:4]:
                    if engine is not None:
                        if rows:
                            engine.finish_year(rows[year_start:],prices[year_start:])
                            year_start=len(rows)
                        engine.open_year(day)
                    screen.reselect(day)
                step=len(past.funds) if day<"2023-01-01" else valid_count
                if day>="2023-01-01":
                    valid_count+=1
                if step%model.STEP==0:
                    fitted=model.fit(past,day)
                    log.append(dict(extra_open_n=0,extra_close_n=0)|fitted.trace)
                vec=past.before(day,us.before(day))
                global_quote=world.before(day)
                if global_quote["date"]!=past.last_us["date"] or global_quote["date"]>us_end:
                    raise ValueError("海外日历错位")
                z=screen.observe(day,global_quote)
                pred=fitted.predict(vec)
                if tcn is not None:
                    row=tcn.take()
                    if row["date"]!=day or row["trained_through"]!=fitted.trace["trained_through"]:
                        raise ValueError("卷积网络训练时点错位")
                    reference=history_vote(vec,pred,float(row["mean"]))
                    refs.append(dict(date=day,us_session=past.last_us["date"],last_cn=past.days[-1],
                                     reference=int(reference),trained_through=row["trained_through"]))
                if engine is not None:
                    engine.before(past, vec, us.last, global_quote, day, pred)
                if day>=first:
                    if len(memory)!=126:
                        raise ValueError("ETF 历史不足")
                    r=forecast(past,fitted,vec,day,pred,float(model.scale_window([*memory,pred["etf"]])))
                    r.update(screen.risk(day,z))
                    r["was_v3_long"] = int(prior_v3 and rows[-1]["date"][:4]==day[:4])
                    r["reasons"] = "|".join(triggers(r))
                    r["local_stop"] = int(veto(r))
                    r["world_stop"] = int(r["shock"]>1.5)
                    prior_v3 = bool(original(r))
                    if engine is not None:
                        r.update(engine.signals(r))
                    for name in policies[part]:
                        r[name+"_target"]=decide(r,name)
                    if writer is None:
                        writer=csv.DictWriter(sink,fieldnames=list(r),lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(r)
                    sink.flush()
                    rows.append(r)
                if pred["etf"] is not None:
                    memory.append(pred["etf"])
                # 只在盘前指令写出后，才揭晓当日境内行情。
                quote=index.take()
                broad=cn.take()
                past.reveal(quote,broad,vec)
                if engine is not None:
                    engine.after(broad)
                if tcn is not None:
                    screen.history.append((day,float(quote["open"]),float(quote["close"]),reference,z))
                if day>=first:
                    prices.append(dict(date=day,open=float(quote["open"]),close=float(quote["close"])))
            if (cn.day or us.day or world.day or us.last["date"]!=us_end or (tcn and tcn.day)
                or len(rows)!=n or rows[0]["date"]!=first or rows[-1]["date"]!=end):
                raise ValueError("历史日历不完整或含多余行情")
            if refs:
                save(folder/"reference.csv",refs)
            save(folder/"fits.csv",log)
            save(folder/"screens.csv",screen.ranks[rank_start:])
            if engine is not None and part!="year25":
                engine.finish_year(rows[year_start:],prices[year_start:])
        yield part,rows,prices


