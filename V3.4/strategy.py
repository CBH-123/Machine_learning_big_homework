"""V3.4 启用条件。每年首日只处理已结束的三个自然年。"""
import math

from evaluate import account, FEE
from policy import candidate, exit_day, original


def measure(rows, prices):
    if (not rows or len(rows) != len(prices) or rows[0]["date"][5:7] != "01"
            or rows[-1]["date"][5:7] != "12"
            or any(x["date"] != p["date"] or x["date"][:4] != rows[0]["date"][:4]
                   for x, p in zip(rows, prices, strict=True))):
        raise ValueError("缺少已结束的完整历史年度")
    base = [original(x) for x in rows]
    changed = [float(original(x) or candidate(x)) for x in rows]
    daily = [account(prices, targets, slip=FEE)[1] for targets in (base, changed)]
    delta = [math.log1p(b["daily_return"]) - math.log1p(a["daily_return"])
             for a,b in zip(*daily, strict=True)]
    return dict(first=rows[0]["date"], last=rows[-1]["date"],
                changes=sum(x!=y for x,y in zip(base,changed,strict=True)),
                log_gain=math.fsum(delta), best_day=max(delta))


def allow(first, history):
    year = int(first[:4])
    if ([int(row["last"][:4]) for row in history] != list(range(year-3, year))
            or any(row["last"] >= first for row in history)):
        raise ValueError("只能使用此前三个年度")
    changes = sum(x["changes"] for x in history)
    wins = sum(x["log_gain"] > 1e-10 for x in history)
    left = math.fsum(x["log_gain"] for x in history) - max(x["best_day"] for x in history)
    return dict(first_target=first, first_input=history[0]["first"], last_input=history[-1]["last"],
                changes=changes, wins=wins, log_ex_best=left,
                allowed=int(changes >= 12 and wins >= 2 and left > 1e-10))


class Strategy:
    def __init__(self):
        self.years = []
        self.decisions = []
        self.year = None
        self.enabled = 0

    def open_year(self, day):
        self.year = day[:4]
        if self.year >= "2023":
            verdict = allow(day, self.years[-3:])
            self.decisions.append(verdict)
            self.enabled = verdict["allowed"]

    def finish_year(self, rows, prices):
        self.years.append(measure(rows, prices))

    def before(self, past, vec, us, world, day, pred):
        # 复用 V3 及其辅助岭回归。这里不再拟合另一组模型。
        if past.days[-1] >= day or us["date"] >= day or world["date"] >= day:
            raise ValueError("报价日期越界")

    def signals(self, row):
        if row["date"][:4] != self.year:
            raise ValueError("缺少年度决定")
        return dict(eligible=int(exit_day(row)), proposed=int(candidate(row)), allowed=self.enabled)

