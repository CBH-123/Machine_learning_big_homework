"""每个交易年只在首个交易日复核增、减仓规则，此后全年保持不变。"""
import math

from evaluate import account
from policy import DIRECTION, PROBES, original, proposal
from pressure import Pressure


def daily_logs(prices, weights):
    """已结束的历史年度重放，按单边 5 bp 手续费另加 5 bp 滑点。"""
    curve = account(prices, weights, slip=.0005)[1]
    return [math.log1p(x["daily_return"]) for x in curve]


def measure(rows, prices):
    if not rows or len(rows) != len(prices) or any(
            x["date"] != p["date"] or x["date"][:4] != rows[0]["date"][:4]
            for x,p in zip(rows, prices)):
        raise ValueError("年度计价数据未对齐")
    base = [original(x) for x in rows]
    simple = daily_logs(prices, base)
    output = {}
    for k in PROBES:
        weights = [w + .5 * DIRECTION[k] * x[k] for w,x in zip(base, rows)]
        delta = [y-x for y,x in zip(daily_logs(prices, weights), simple)]
        output[k] = (sum(x[k] for x in rows), math.fsum(delta), max(delta))
    return output


def admit(first, history):
    """过去三个年度各以空仓开始，控制个别大涨日对结果的影响。"""
    year = int(first[:4])
    if [int(item[0][:4]) for item in history] != list(range(year-3, year)):
        raise ValueError("只能使用前三个完整年度")
    if not all(last < first for last, _ in history):
        raise ValueError("不能按当年表现改变规则")
    log = []
    for key in PROBES:
        counts, gains, best = zip(*(a[key] for _,a in history))
        remaining = math.fsum(gains)-max(best)
        wins = sum(g > 1e-10 for g in gains)
        active = int(sum(counts) >= 12 and wins >= 2 and remaining > 1e-10)
        log.append(dict(first_target=first, last_input=history[-1][0], probe=key,
                        changes=sum(counts), gain_y3=gains[0], gain_y2=gains[1], gain_y1=gains[2],
                        wins=wins, log_ex_best=remaining, allow=active))
    return log


class Annual(Pressure):
    def __init__(self):
        super().__init__()
        self.past = []
        self.checks = []
        self.enabled = {}
        self.active_year = None

    def open_year(self, first):
        if first[:4] < "2023":
            self.enabled = {key:0 for key in PROBES}
        else:
            log = admit(first, self.past[-3:])
            self.checks.extend(log)
            self.enabled = {x["probe"]:x["allow"] for x in log}
        self.active_year = first[:4]

    def finish_year(self, rows, prices):
        if rows[-1]["date"][5:7] != "12" or rows[0]["date"][5:7] != "01":
            raise ValueError("只允许已结束的历史年用于选取下一年的规则")
        self.past.append((rows[-1]["date"], measure(rows, prices)))

    def signals(self, r):
        if r["date"][:4] != self.active_year:
            raise ValueError("未锁定本年度")
        values = super().signals(r)
        return {**values, **proposal(r | values),
                **{"allow_"+k: flag for k, flag in self.enabled.items()}}

