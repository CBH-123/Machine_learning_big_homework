"""按日释放价格。只在盘前预测和仓位全部写出后，读取当日境内日线。"""
from collections import deque
from contextlib import ExitStack
import csv
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from threadpoolctl import threadpool_limits
import model
from strategy import price_signals, COST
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


def predict(day, past, us, fitted, vector, memory, trail):
    # 美东 18:00 为保守的可用时间假设，无法验证实际发布或修订时点。
    known = datetime.fromisoformat(us+" 18:00").replace(tzinfo=NY).astimezone(CN)
    decision = datetime.fromisoformat(day+" 09:00").replace(tzinfo=CN)
    through = fitted.trace["trained_through"]
    if not (through <= past.days[-1] < day and us < day and known < decision):
        raise ValueError(f"{day} 信息可用时间越界")
    scores = fitted.predict(vector)
    z = model.scale_window([*memory, scores["etf"]]) if len(memory) == 126 else None
    memory.append(scores["etf"])
    extra = fitted.enhanced(vector)
    new = price_signals(scores | extra)
    gate = max(COST, float(np.quantile(trail, .75))) if len(trail)==126 else None
    trail.append(new["blend_open"])
    if day < "2021-01-01":
        return None
    if z is None or gate is None:
        raise ValueError("ETF 或预测门槛预热不足")
    prev = past.cn[-1][3]
    r = dict(date=day, decision_bjt=day+" 09:00", last_cn=past.days[-1], us_session=us,
             assumed_us_bjt=known.strftime("%Y-%m-%d %H:%M"), trained_through=through,
             prev_close=prev, original_predicted_close=prev*(1+scores["close_ret"]),
             predicted_close=prev*(1+new["blend_close"]), **scores, etf_z=z)
    r.update({k: vector[k] for k in ("index", "sector", "rank", "volume63")})
    r.update(extra)
    r.update(**new,rolling_entry=gate)
    return r

LIMITS = {"development": ("2021-01-04", "2023-12-29", "2023-12-29", 727),
          "confirmation": ("2024-01-02", "2025-10-09", "2025-10-08", 426)}


def checked_files(part):
    """只接受三份已登记的历史表。没有考核分区入口。"""
    from hashlib import sha256
    if part not in LIMITS:
        raise ValueError(part)
    manifest = (ROOT/"inputs.sha256").read_text("ascii").splitlines()
    expected = {name:digest for digest,name in (x.split("  ",1) for x in manifest)}
    files = {}
    for name in ("index","china","us"):
        key = f"data/{part}/{name}.csv"
        path = ROOT/key
        if sha256(path.read_bytes()).hexdigest() != expected[key]:
            raise ValueError("历史文件不在许可清单中 "+key)
        files[name] = path
    return files


def stream(dest, policies, decide, *, confirm=False):
    past, memory = model.History(), deque(maxlen=126)
    trail = deque(maxlen=126)
    fitted, us_previous, count = None, None, 0
    sections = ["development","confirmation"] if confirm else ["development"]
    for part in sections:
        first, end, us_end, expected = LIMITS[part]
        folder = dest/part
        folder.mkdir(parents=True,exist_ok=True)
        files = checked_files(part)
        records, bars, fits = [], [], []
        with ExitStack() as stack, threadpool_limits(1):
            def feed(name, last=None):
                return Tape(stack.enter_context(files[name].open(encoding="utf-8-sig",newline="")),last)
            index, china, usa = feed("index"),feed("china"),feed("us",us_previous)
            sink = stack.enter_context((folder/"signals.csv").open("x",encoding="utf-8-sig",newline=""))
            writer = None
            while index.day:
                day = index.day
                if day>end or (part=="confirmation" and day<first):
                    raise ValueError(f"{day} 行情越界")
                if day < "2015-01-01":
                    index.take()
                    continue
                if day >= "2018-01-01" and china.day != day:
                    raise ValueError(f"{day} 境内行情错位")
                us = usa.before(day)
                if us["date"]>us_end:
                    raise ValueError("美股越界")
                # 早期以 2018 年起点计算批次。2023 起延续 V3.1 的重训时钟，跨年不复位。
                if day < "2023-01-01":
                    refit = day >= "2020-01-01" and len(past.cn) >= model.N+62 and len(past.funds)%model.STEP==0
                else:
                    refit = count%model.STEP == 0
                    count += 1
                if refit:
                    fitted = model.fit(past,day)
                    if day >= first:
                        fits.append(fitted.trace)
                vector = past.before(day,us)
                if fitted is not None:
                    row = predict(day,past,us["date"],fitted,vector,memory,trail)
                    if row is not None:
                        for name in policies[part]:
                            row[name+"_target"] = decide(row,name)
                        if writer is None:
                            writer = csv.DictWriter(sink,fieldnames=list(row),lineterminator="\n")
                            writer.writeheader()
                        writer.writerow(row)
                        sink.flush()
                        records.append(row)
                quote = index.take()
                past.reveal(quote,china.take() if day>="2018-01-01" else None,vector)
                if day>=first:
                    bars.append(dict(date=day,open=float(quote["open"]),close=float(quote["close"])))
            if china.day or len(records)!=expected or records[0]["date"]!=first or records[-1]["date"]!=end:
                raise ValueError("历史日历不完整")
            # 最后一个本地交易日之后才承接同日美股，供下一段盘前使用。
            if usa.day and usa.day==end:
                usa.take()
            if usa.day or usa.last["date"]!=us_end:
                raise ValueError("境外日历错误")
            us_previous = usa.last
        save(folder/"fits.csv",fits)
        yield part,records,bars


