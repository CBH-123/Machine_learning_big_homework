"""V3.6 第二轮。默认只使用截至 2024 年的开发分区。--review 在校验两次锁定后推进到历史截止日。"""
import argparse
from datetime import datetime
from hashlib import sha256
from itertools import groupby
from pathlib import Path

from evaluate import account, paired, summarize
from increment import Increment
from policy import BASE, CURRENT, original, veto
from report import concentration, decide_review, dump, signal_report
from run import run as pilot, source
from walk import ROOT, LIMITS, save, stream
from world import BOUND

NAMES = (BASE, "always", "control", CURRENT)
PILOT = ROOT / "development_lock.json"


def allowed(r):
    """只允许在同一年内首次正常退出时少卖半仓，任何强制退出均不延迟。"""
    return bool(r["was_v3_long"] and not original(r) and not veto(r) and r["shock"] <= BOUND)


def targets(r):
    base = original(r)
    defer = .5 if allowed(r) else 0.
    score = r["control"] + r["calendar"]
    return {BASE: base, "always": base + defer, "control": base + defer*(r["control"] > 0),
            CURRENT: base + defer*(score > 0)}


def decide(row, name):
    return targets(row)[name]


class CalendarModel(Increment):
    def signals(self, row):
        result = super().signals(row)
        inputs = row | result
        values = targets(inputs)
        return dict(**result, eligible=int(allowed(inputs)),
                    predicted_return=result["control"] + result["calendar"],
                    action="defer" if values[CURRENT] != values[BASE] else "none")


def development_sensitivity(dest, rows, bars):
    """记录第二轮开发时比较的阈值和过滤方法。只在截至 2024 年的旧年份生成。"""
    if rows[-1]["date"] != LIMITS["year24"][1]:
        raise ValueError("探索分区越界")

    def variants(r):
        a, b = r["control"], r["calendar"]
        normal = bool(not veto(r) and r["shock"] <= BOUND and not original(r))
        exits = normal and bool(r["was_v3_long"])
        plans = dict(v3=False, always=exits)
        for name, pred in (("control", a), ("calendar_only", b), ("shrink", a+.5*b), ("sum", a+b)):
            for threshold in (0, 5, 10):
                plans[f"{name}_{threshold}"] = exits and pred > threshold/10000
        for name, test in (("positive", min(a,b)>0), ("buffer", a>.0005 and b>0),
                           ("delta", a>0 and b>.0005), ("joint", a+b>.001 and b>0)):
            plans[name] = exits and test
            plans["all_flat_"+name] = normal and test
        return {k:original(r)+.5*v for k,v in plans.items()}

    plans = [variants(r) for r in rows]
    spans = [(y,list(g)) for y,g in groupby(range(len(rows)), key=lambda j:rows[j]["date"][:4])]
    spans.append(("development", range(len(rows))))
    out = []
    for year, ix in spans:
        quotes = [bars[j] for j in ix]
        for key in plans[0]:
            weights = [plans[j][key] for j in ix]
            base, stress, high = [account(quotes, weights, slip)[0] for slip in (0., .0005, .001)]
            out.append(dict(period=year, rule=key, selected=int(key=="sum_0"), n=weights.count(.5),
                            net=base["net_return"], dd=base["max_drawdown"],
                            stress_net=stress["net_return"], high_slip_net=high["net_return"]))
    save(dest/"sensitivity.csv",out)


def describe(dest, period, rows, bars):
    folder = dest/period
    stats, daily = summarize(folder, period, rows, bars, NAMES)
    metrics = {s["strategy"]:s for s in stats if s["period"]==period}
    print(period, " ".join(f"{k} {s['net']:.2%} / {s['dd']:.2%}" for k,s in metrics.items()), flush=True)
    def gap(name):
        return {k:metrics[CURRENT][k]-metrics[name][k] for k in
                ("net","dd","stress_net","stress_dd","high_slip_net","high_slip_dd","orders")}

    # 把最后一天的次日开盘和误差留空，避免跨段取价。
    forecasts = []
    for i, r in enumerate(rows):
        op = bars[i]["open"]
        nxt = bars[i+1]["open"] if i+1<len(rows) else None
        forecasts.append(dict(date=r["date"],eligible=r["eligible"],control=r["control"],
                              calendar=r["calendar"],predicted_return=r["predicted_return"],
                              implied_next_after_open=op*(1+r["predicted_return"]),
                              actual_return=nxt/op-1 if nxt is not None else "",
                              control_target=r["control_target"],v36_target=r["v36_target"]))
    save(folder/"open_predictions.csv",forecasts)
    signal_report(folder,rows,bars)
    tests = {k:paired(daily,k,CURRENT) for k in (BASE,"control","always")}
    dump(folder/"paired.json",tests)
    details, changes = concentration(bars,rows)
    # 清除第一轮专用的分组计数。第二轮只有一种操作。
    details = {k:v for k,v in details.items() if not k.startswith(("count_","net_without_"))}
    if changes:
        save(folder/"changes.csv",changes)
    dump(folder/"concentration.json",details)
    return dict(difference=gap(BASE), concentration=details, paired=tests[BASE],
                vs_control=gap("control"), vs_unconditional=gap("always"))


def selection(studies):
    # 两轮使用相同的最低收益、回撤和集中度标准，第二轮另查新增信息能否独立贡献收益。
    result = decide_review(studies)
    checks = result["checks"]
    for k in ("comparable","year25"):
        checks[k+"_increment"] = studies[k]["vs_control"]["net"] > 1e-10
        checks[k+"_filtered"] = studies[k]["vs_unconditional"]["net"] > 1e-10
    result["historical_candidate"] = CURRENT if all(checks.values()) else BASE
    result["positive_lower_bound"] = result["paired_interval_bp"][0] > 0
    return result


def sources():
    return source() | {n:sha256((ROOT/n).read_bytes()).hexdigest()
                       for n in ("final.py",PILOT.name)}


def freeze(before, rows):
    return dict(source=before, last_development=rows[-1]["date"], review=list(LIMITS["year25"]),
                design="Only first non-vetoed exit in the same year. Keep half for one session if control + calendar > 0. No entry from cash.",
                changed=[r["date"] for r in rows if r["action"]=="defer"],
                criteria="Two yearly wins. Full period and last partition must beat V3 at 0/5/10 bp slippage, DD no worse at 0/5 bp. Full period ahead after undoing top 3. Beat control and unconditional delay in both periods at zero slippage.",
                roles="2020-2024 development including failed pilot. 2025 historical review only. Earlier projects already studied this interval.")


def run(dest, review=False, lock=ROOT/"validation_lock.json"):
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError("实验结果已存在，请指定空目录")
    before = sources()
    # 完整保存第一轮的失败记录。此轮已经连败两年，无法再满足至少两年领先的条件。
    pilot(dest/"pilot","year24",PILOT)
    model = CalendarModel()
    replay = stream(dest, {k:NAMES for k in LIMITS}, decide,
                    through="year25" if review else "year24", engine=model)
    cursor = 0
    studies, signals, prices = {}, [], []
    for expected in ("early","year23","year24"):
        k, rows, bars = next(replay)
        if k!=expected:
            raise ValueError("开发分段错误")
        save(dest/k/"increment_fits.csv",model.log[cursor:])
        cursor = len(model.log)
        studies[k] = describe(dest,k,rows,bars)
        signals.extend(rows)
        prices.extend(bars)
    development_sensitivity(dest,signals,prices)
    dump(dest/"frozen.json",freeze(before,signals))
    if not review:
        print("第二轮规则和调整日期已锁定于", signals[-1]["date"],flush=True)
        return
    if before!=sources() or (dest/"frozen.json").read_bytes()!=lock.read_bytes():
        raise ValueError("第二轮锁定不一致，未读取 2025 分区")
    k, rows, bars = next(replay)
    if k!="year25":
        raise ValueError("复核分段错误")
    save(dest/k/"increment_fits.csv",model.log[cursor:])
    studies[k] = describe(dest,k,rows,bars)
    signals.extend(rows)
    prices.extend(bars)
    start = LIMITS["early"][3]
    studies["comparable"] = describe(dest,"comparable",signals[start:],prices[start:])
    dump(dest/"summary.json",studies)
    result = selection(studies)
    dump(dest/"decision.json",result)
    print("依据事前标准保留",result["historical_candidate"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/".cache"/datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    parser.add_argument("--review",action="store_true")
    parser.add_argument("--lock",type=Path,default=ROOT/"validation_lock.json")
    args=parser.parse_args()
    print("输出目录",args.out,flush=True)
    run(args.out,args.review,args.lock)

