"""按中国收盘时点切分源文件。建模目录只需要四份历史快照。"""
import csv
from datetime import date
import math
from pathlib import Path
import re

import market_data
from settings import MARKET, PROJECT_ROOT
from experiments.overnight_reversal import market
from experiments.relative_reversal import snapshot

CUTOFF = str(MARKET.training_cutoff)
FIRST = str(MARKET.start)
LAST = str(MARKET.end)
HOME = PROJECT_ROOT / "data" / "auxiliary" / "locked_walk"
HISTORY = HOME / "history"
EXAM = HOME / "exam"
OUTPUT = PROJECT_ROOT / "outputs" / "locked_walk"
NAMES = ("index.csv", "china.csv", "us.csv", "world.csv")
US = NAMES[2:]


def teacher():
    with market.RAW.open(encoding="gb18030") as f:
        for line in f:
            if re.match(r"^\d{4}/\d{2}/\d{2}", line.strip()):
                day, *q = line.split()
                yield dict(zip(market_data.FIELDS, (day.replace("/", "-"), *q), strict=True))


def csv_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def split(path, exam=False):
    """历史导出遇到最后一条合格行情立即停止，禁止把其余记录写入历史文件。"""
    sources = [teacher(), csv_rows(snapshot.DATA / snapshot.CN),
               csv_rows(market.USA), csv_rows(snapshot.DATA / snapshot.US)]
    for name, source in zip(NAMES, sources, strict=True):
        # 10 月 9 日美股收盘在北京时间 10 月 10 日清晨，归入考核输入。
        limit = ("2025-10-08" if name in US else CUTOFF)
        target = path / name
        if target.exists():
            raise FileExistsError(target)
        rows = []
        for r in source:
            day = r["date"]
            if exam:
                if day <= limit:
                    continue
                if day > LAST or (name in US and day == LAST):
                    break
            rows.append(r)
            if not exam and day == limit:
                break
            if exam and name not in US and day == LAST:
                break
        if not exam and rows[-1]["date"] != limit:
            raise ValueError(f"缺少历史截止行 {name}")
        validate(rows, name, exam)
        market.write_csv(target, rows)
        print(name, len(rows), rows[0]["date"], rows[-1]["date"])


def validate(rows, name, exam=False):
    days = [r["date"] for r in rows]
    if not days or days != sorted(set(days)):
        raise ValueError(f"{name} 为空、重复或乱序")
    for d in days:
        if str(date.fromisoformat(d)) != d:
            raise ValueError("日期格式错误")
    if exam:
        if name in US:
            valid = days[0] >= CUTOFF and days[-1] < LAST
        else:
            valid = days[0] == FIRST and days[-1] == LAST
    else:
        valid = days[-1] < CUTOFF if name in US else days[-1] == CUTOFF
    if not valid:
        raise ValueError(f"{name} 越过时间边界")


def parse_price(q):
    values = [float(q[k]) for k in market_data.FIELDS[1:]]
    op, hi, lo, cl, volume, amount = values
    if (not all(math.isfinite(x) for x in values) or min(volume, amount) <= 0
            or not 0 < lo <= min(op, cl) <= max(op, cl) <= hi):
        raise ValueError("创业板日线错误")
    return dict(zip(market_data.FIELDS, (date.fromisoformat(q["date"]), *values), strict=True))


def history(path=HISTORY):
    tables = []
    for name in NAMES:
        rows = list(csv_rows(path / name))
        validate(rows, name)
        tables.append(rows)
    prices, local, us, world = tables
    if [r["date"] for r in prices if r["date"] >= "2018"] != [q["date"] for q in local]:
        raise ValueError("境内辅助日历错误")
    if [r["date"] for r in us if r["date"] >= world[0]["date"]] != [q["date"] for q in world]:
        raise ValueError("境外辅助日历错误")
    return [parse_price(r) for r in prices], local, us, world


def fingerprints(path=HISTORY):
    return {name: market.digest(path / name) for name in NAMES}
