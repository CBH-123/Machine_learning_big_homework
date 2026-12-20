"""按日释放价格。只在盘前预测和仓位全部写出后，读取当日境内日线。"""
from collections import deque
from contextlib import ExitStack
import csv
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from threadpoolctl import threadpool_limits
import model

ROOT = Path(__file__).resolve().parent
FIRST, LAST = "2025-10-10", "2026-10-23"
CN, NY = ZoneInfo("Asia/Shanghai"), ZoneInfo("America/New_York")
# 两个字段分别用于价格入场与分仓。其他入场和风险条件相同。
ARMS = {
    "close": ("close_ret", "close_ret"),
    "size_open": ("close_ret", "open_ret"),
    "open": ("open_ret", "open_ret"),
}


def decide(r):
    common, veto = [], []
    if r["index"] < -.01:
        common.append("index")
    if r["sector"] < -1:
        common.append("sector")
    if r["rank"] > .75:
        common.append("rank")
    if r["etf_z"] > 1.5:
        common.append("etf")
    if r["gate"] <= -.003:
        veto.append("gate")
    if r["volume63"] < -1.5:
        veto.append("volume")
    out = {"veto": "|".join(veto)}
    for name, (entry, size) in ARMS.items():
        reasons = common.copy()
        if r[entry] > .0015 and r["utility"] > .5:
            reasons.append("price")
        out[name+"_reasons"] = "|".join(reasons)
        out[name+"_target"] = 0. if veto or not reasons else (1. if r[size] > 0 else .5)
    return out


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


def predict(day, past, us, fitted, vector, memory):
    # 美东 18:00 为保守的可用时间假设，无法验证实际发布或修订时点。
    known = datetime.fromisoformat(us+" 18:00").replace(tzinfo=NY).astimezone(CN)
    decision = datetime.fromisoformat(day+" 09:00").replace(tzinfo=CN)
    through = fitted.trace["trained_through"]
    if not (through <= past.days[-1] < day and us < day and known < decision):
        raise ValueError(f"{day} 信息可用时间越界")
    scores = fitted.predict(vector)
    z = model.scale_window([*memory, scores["etf"]]) if len(memory) == 126 else None
    memory.append(scores["etf"])
    if day < "2023-01-01":
        return None
    if z is None:
        raise ValueError("ETF 标准化预热不足")
    prev = past.cn[-1][3]
    r = dict(date=day, decision_bjt=day+" 09:00", last_cn=past.days[-1], us_session=us,
             assumed_us_bjt=known.strftime("%Y-%m-%d %H:%M"), trained_through=through,
             prev_close=prev, predicted_close=prev*(1+scores["close_ret"]), **scores, etf_z=z)
    r.update({k: vector[k] for k in ("index", "sector", "rank", "volume63")})
    r.update(decide(r))
    return r


def stream(data, output, history_only=False):
    past = model.History()
    memory = deque(maxlen=126)
    fitted = None
    sections = ("history",) if history_only else ("history", "exam")
    for part in sections:
        live = part == "exam"
        dest = output/("exam" if live else "validation")
        dest.mkdir(parents=True, exist_ok=True)
        records, fits, bars = [], [], []
        with ExitStack() as stack, threadpool_limits(1):
            def feed(name, last=None):
                source = stack.enter_context((data/part/(name+".csv")).open(encoding="utf-8-sig", newline=""))
                return Tape(source, last)

            index, china, usa = feed("index"), feed("china"), feed("us", past.last_us)
            sink = stack.enter_context((dest/"signals.csv").open("x", encoding="utf-8-sig", newline=""))
            writer = None
            while index.day:
                day = index.day
                if (live and (not FIRST <= day <= LAST or (not records and day != FIRST))) or (not live and day >= FIRST):
                    raise ValueError(f"分区越界 {day}")
                if day < "2015-01-01":
                    index.take()
                    continue
                if day >= "2018-01-01" and china.day != day:
                    raise ValueError(f"境内日历错位 {day}")
                us = usa.before(day)
                active = day >= "2023-01-01"
                # 2022 只预热 ETF 预测，沿用从 2018 年首日计数的重训时钟。
                warm = day.startswith("2022") and len(past.funds) % model.STEP == 0
                if warm or (active and len(records) % model.STEP == 0):
                    fitted = model.fit(past, day)
                    if active:
                        fits.append(dict(batch=len(fits)+1, **fitted.trace))
                vector = past.before(day, us)
                if fitted is not None:
                    row = predict(day, past, us["date"], fitted, vector, memory)
                    if row is not None:
                        if writer is None:
                            writer = csv.DictWriter(sink, fieldnames=list(row), lineterminator="\n")
                            writer.writeheader()
                        writer.writerow(row)
                        sink.flush()
                        records.append(row)

                # 当天价格只在这里揭晓。后续计算不回写盘前记录。
                quote = index.take()
                past.reveal(quote, china.take() if day >= "2018-01-01" else None, vector)
                if active:
                    bars.append(dict(date=day, open=float(quote["open"]), close=float(quote["close"])))

            expected = (252, FIRST, LAST) if live else (668, "2023-01-03", "2025-10-09")
            if (china.day or usa.day or not records or
                    (len(records), records[0]["date"], records[-1]["date"]) != expected):
                raise ValueError(f"{part} 行情长度或区间错误")
            save(dest/"fits.csv", fits)
        yield dest, records, bars

