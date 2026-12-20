"""已冻结结果的事后核算。只读取策略输出，独立按相邻开盘价计算延持的盈亏。"""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parent
FEE = .0005


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def export(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def cost(slip):
    # v3 卖出再买入时每单位资产的损耗，用于核算 v34 省掉的往返成本。
    return math.log((1+slip)*(1+FEE) / ((1-slip)*(1-FEE)))


def binary(rows, key, slip):
    """从每日目标重建二元仓位策略的净值，不调用回测器或读取成交数量。"""
    wealth = peak = 100000.
    owned = False
    drawdown, last = 0., 0.
    for i, r in enumerate(rows):
        op, cl = float(r["open"]),float(r["close"])
        last_day = i == len(rows)-1
        if owned:
            wealth *= op / last
        target = float(r[key+"_target"])
        if target not in (0.,1.):
            raise ValueError("需要二元持仓")
        if owned and not target:
            wealth *= (1-slip)*(1-FEE)
            owned = False
        elif not owned and target and not last_day:
            wealth /= (1+slip)*(1+FEE)
            owned = True
        if owned:
            wealth *= cl / op
            if last_day:
                wealth *= (1-slip)*(1-FEE)
        if not slip and abs(wealth-float(r[key+"_equity"]))>1e-5:
            raise ValueError((key,r["date"],"净值不符"))
        peak = max(peak,wealth)
        drawdown = max(drawdown,1-wealth/peak)
        last = cl
    return wealth/100000.-1, drawdown


def episodes(rows):
    records = []
    for i, r in enumerate(rows):
        if r["v3_target"] == r["v34_target"]:
            continue
        if (i == 0 or not float(rows[i-1]["v3_weight"]) or float(r["v3_target"]) != 0
                or float(r["v34_target"]) != 1 or i+1 >= len(rows)):
            raise ValueError("本批次的延持区间应从原版持仓开始，且存在次日开盘")
        after = rows[i+1]
        if (after["v3_target"] != after["v34_target"] or
                abs(float(after["v3_weight"])-float(after["v34_weight"]))>1e-10):
            raise ValueError("延持后两组仓位应恢复一致")
        move = math.log(float(after["open"])/float(r["open"]))
        avoided = int(float(after["v3_weight"]) > .5)
        gain = move + avoided*cost(0)
        records.append(dict(date=r["date"], end=after["date"], price_move=math.expm1(move),
                            saved_round_trip=avoided, net_log_advantage=gain,
                            relative_advantage=math.expm1(gain)))
    return records


def capture(source, out):
    out.mkdir(parents=True,exist_ok=True)
    funnel = []
    for part in ("year23","year24","year25"):
        signals = read(source/part/"signals.csv")
        exits = [x for x in signals if int(x["eligible"])]
        dips = [x for x in exits if float(x["index"]) < 0]
        funnel.append(dict(year=signals[0]["date"][:4],days=len(signals),eligible=len(exits),
                           down=len(dips), foreign_yes=sum(float(x["foreign_open"])>FEE for x in dips),
                           blend_yes=sum(float(x["blend_open"])>0 for x in dips),
                           foreign_median_bp=median(float(x["foreign_open"])*10000 for x in dips),
                           blend_median_bp=median(float(x["blend_open"])*10000 for x in dips),
                           extended=sum(x["v3_target"] != x["v34_target"] for x in signals)))
    summary = {}
    for period in ("development_run","year25","comparable"):
        folder = source/period
        rows = read(folder/"daily.csv")
        metrics = {x["strategy"]:x for x in read(folder/"metrics.csv") if x["period"]==period}
        trades = episodes(rows)
        for slip, prefix in ((0.,""),(.0005,"stress_"),(.001,"high_slip_")):
            for key in ("v3","v34"):
                ret, dd = binary(rows,key,slip)
                if max(abs(ret-float(metrics[key][prefix+"net"])),
                       abs(dd-float(metrics[key][prefix+"dd"])))>1e-10:
                    raise ValueError((period,key,"费用或回撤不符"))
            total = math.fsum(math.log1p(t["price_move"])+t["saved_round_trip"]*cost(slip) for t in trades)
            check = (math.log1p(float(metrics["v34"][prefix+"net"])) -
                     math.log1p(float(metrics["v3"][prefix+"net"])))
            if abs(total-check)>1e-10:
                raise ValueError((period,prefix,"延持无法解释净值差"))
        gains = sorted(t["net_log_advantage"] for t in trades)
        summary[period] = dict(count=len(trades), positive=sum(v>0 for v in gains),
                               saved_round_trips=sum(t["saved_round_trip"] for t in trades),
                               relative_gain=math.expm1(math.fsum(gains)),
                               ex_best_three_episodes=(math.expm1(math.fsum(gains[:-3])) if len(gains)>3 else None))
        if period=="comparable":
            export(out/"episodes.csv",trades)
    export(out/"trigger_counts.csv",funnel)
    with (out/"summary.json").open("x",encoding="utf-8",newline="\n") as file:
        json.dump(summary,file,indent=2,allow_nan=False)
        file.write("\n")
    print("逐日净值、三档费用和每次延持的贡献均已核对。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=ROOT/"outputs")
    parser.add_argument("--out",type=Path,default=ROOT/".cache/audit")
    args = parser.parse_args()
    capture(args.source,args.out)

