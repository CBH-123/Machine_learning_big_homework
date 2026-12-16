"""Retrospective interaction with the existing bear filter. No new thresholds."""
from math import prod

import compare
import optimize
import risk
import strategy
from experiments import switch_review as sw
from experiments.close_seeds import read_inputs, load, write_csv


def main():
    prices, archive = read_inputs("course")
    close = {str(p["date"]): p["close"] for p in prices}
    raw = load("history")+load("course")
    periods = {**sw.HISTORY, **sw.COURSE}
    outputs, years, routes = [], [], {}
    scores, diffs, summary = {}, {}, {}
    for stage in ("history","course"):
        for r in strategy.read(sw.OUT/f"{stage}_metrics.csv"):
            scores[r["period"],r["source"],r["rule"]] = r
        for r in strategy.read(sw.OUT/f"{stage}_differences.csv"):
            if r["reference"]=="same_rule_default" and r["rule"]=="original":
                diffs[r["period"]] = r
        for r in strategy.read(sw.OUT/f"{stage}_seed_summary.csv"):
            summary[r["period"],r["rule"]] = r
    for p in periods:
        if p in ("early","history"):
            continue
        a,b = (scores[p,s,"original"] for s in (sw.SINGLE,sw.MEAN))
        diff = diffs[p]
        row = dict(period=p, days=diff["days"], default_ridge=a["fallback_days"], avg_ridge=b["fallback_days"],
                   votes=diff["vote_diff"], branches=diff["route_diff"], weights=diff["target_diff"])
        for rule in ("dual_only","original"):
            row[rule+"_default"] = scores[p,sw.SINGLE,rule]["total_return"]
            row[rule+"_avg"] = scores[p,sw.MEAN,rule]["total_return"]
            row[rule+"_wins"] = summary[p,rule]["mean10_beats"]
        years.append(row)
    write_csv(sw.OUT/"annual_comparison.csv", years)
    for src in (sw.SINGLE, sw.MEAN):
        records = sw.rebuilt_records(archive,raw,sw.SOURCES[src],close)
        arms = sw.branches(prices,records)
        reference = optimize.relative_plans(prices,records,sw.WINDOW)
        for r,old in zip(arms["relative504"],reference,strict=True):
            before_guard = r["ridge"] if r["switched"] else r[strategy.BASE]
            if before_guard != old["strategy_weight"]:
                raise ValueError("相对切换路径与既有实现不一致")
        for name, path in arms.items():
            for period,dates in periods.items():
                orders = sw.within(path,dates)
                stats = sw.run_period(prices,orders,period,sw.MAIN)
                sw.verify(stats, scores[period,src,name])
                if period=="course":
                    ledger = compare.audited_run(prices,sw.MAIN,orders)
                    if ledger != routes.setdefault(src,ledger):
                        raise ValueError("考核期同源账本不一致")
            if name not in ("original","confirm2"):
                continue
            extended = risk.bear_filter(prices,[{**r,"bear_base_weight":r["strategy_weight"]} for r in path])
            for p, dates in periods.items():
                orders = sw.within(extended,dates)
                base = sw.run_period(prices,orders,p,"bear_upgrade")
                stress = sw.run_period(prices,orders,p,"bear_upgrade",.001)
                if name=="original":
                    stage = "course" if p=="course" else "history"
                    sw.verify(base,sw.refit_reference(stage)[p,src,"bear_upgrade"])
                outputs.append(dict(period=p,source=src,rule=name,**base,
                                    stress_net=stress["total_return"],stress_dd=stress["max_drawdown"]))
    write_csv(sw.OUT/"bear_interaction.csv",outputs)
    fees = sw.settings.TRADING.fee_rate
    gaps = []
    for src, ledger in routes.items():
        trades = ledger["trades"]
        orders = [r for r in strategy.read(sw.OUT/"course_daily.csv")
                  if r["source"]==src and r["rule"]=="original"]
        opens = {str(p["date"]):p["open"] for p in prices}
        gross = prod(opens[b["date"]]/opens[a["date"]] for a,b in zip(orders,orders[1:])
                     if float(a["weight"])>0)
        if len(trades)%2 or any(t["time"]!="09:30" for t in trades):
            raise ValueError("需要完整开盘买卖")
        factor = ((1-fees)/(1+fees))**(len(trades)//2)
        if abs(gross*factor-1-ledger["metrics"]["total_return"]) > 1e-9:
            raise ValueError("开盘区间与账本不符")
        gaps.append(dict(source=src,round_trips=len(trades)//2,gross=gross-1,
                         fee_factor=factor,net=gross*factor-1))
    write_csv(sw.OUT/"course_bridge.csv",gaps)


if __name__=="__main__":
    main()
