"""Four fixed monthly policies on identical signals. Keep the original strategy intact."""
from itertools import combinations, product
from math import fsum, log1p, prod
from statistics import fmean, median
import argparse
import json

import compare
import settings
import strategy
import backtest
from experiments.close_seeds import load, read_inputs, write_csv, write_json, SEEDS
from experiments.close_ensemble import (
    MEMBERS, SINGLE, MEAN, OUT as PREVIOUS, HISTORY, COURSE, YEARS,
    rebuilt_records, within, run_period, MAIN, check_history,
)

OUT = settings.output_dir("switch_review")
SOURCES = {**MEMBERS, MEAN: SEEDS}
RULES = ("original", "dual_only", "relative504", "confirm2")
WINDOW = 504
PROTOCOL = {
    "rules": list(RULES), "sources": list(SOURCES),
    "original": "Monthly prior 504 dual log returns: sum > stdev * sqrt(504).",
    "dual_only": "Always use dual votes. No fallback or protection.",
    "relative504": "Compare prior 504 net log returns. Dual must strictly beat Ridge.",
    "confirm2": "Original test must favor the other branch for two successive month reviews, both directions.",
    "insufficient_history": "Ridge", "guard": "same two_stage_midcap whenever Ridge selected",
    "switches": "Changes vs preceding trading session, including boundary day; no artificial reset.",
    "evaluation": "Cash-start ledger for each year and block; continuous shadows since 2016.",
    "comparison": "Within each source compare with original. Compare mean10 with default under each rule.",
    "sensitivity": "All 45 pairs of single seeds, same rule. Listed rates are fractions of days.",
    "scope": "Retrospective diagnostic only. No promotion or selection by formal returns.",
    "history_checks": "For each fixed source, check both historical blocks for no lower net return and "
                      "no higher drawdown, plus >=1 higher return, no higher worst annual drawdown "
                      "and no lower pre-course return under 10bp extra one-way slippage. No automatic substitution.",
}


def protocol():
    return dict(fixed=PROTOCOL, hashes={name: compare.file_hash(settings.PROJECT_ROOT/name) for name in (
        "experiments/switch_review.py", "experiments/close_ensemble.py", "experiments/close_seeds.py",
        "outputs/close_ensemble/history_returns.csv", "outputs/close_ensemble/history_decision.json",
        "run.py", "strategy.py", "settings.py", "backtest.py", "compare.py")})


def confirm(requests, required=2):
    """One boolean per month, True means use Ridge. Evidence must be consecutive."""
    ridge, pending = True, 0
    out = []
    for request in requests:
        pending = pending+1 if request != ridge else 0
        if pending == required:
            ridge, pending = request, 0
        out.append(ridge)
    return out


def log_path(prices, records, key):
    orders = [{**r, "strategy_weight": r[key]} for r in records]
    run = backtest.replay(prices, orders, {"kind": "forecast_weight", "name": key},
                          liquidate_at_end=False, rebalance_on_weight_change_only=True)
    backtest.verify_consensus_ledger(prices, orders, run, liquidate_at_end=False)
    return [log1p(r["daily_return"]) for r in run["curve"][1:]]


def relative(dual, ridge, i):
    return i < WINDOW or fsum(dual[i-WINDOW:i]) <= fsum(ridge[i-WINDOW:i])


def branches(prices, records):
    base = strategy.plans_for(prices, records, (strategy.PRIMARY,))[strategy.PRIMARY]
    dual = log_path(prices, records, strategy.BASE)
    ridge = log_path(prices, records, "ridge")
    starts = [i for i,r in enumerate(base) if not i or
              r["target_date"][:7] != base[i-1]["target_date"][:7]]
    confirmed = confirm([base[i]["switched"] for i in starts])
    paths = {k: [] for k in RULES}
    for idx, i in enumerate(starts):
        route = dict(original=base[i]["switched"], dual_only=False, relative504=relative(dual,ridge,i),
                     confirm2=confirmed[idx])
        end = starts[idx+1] if idx+1 < len(starts) else len(base)
        for r in base[i:end]:
            for rule, use_ridge in route.items():
                orders = paths[rule]
                flipped = bool(orders and orders[-1]["switched"] != use_ridge)
                orders.append({**r, "switched": use_ridge, "flip": flipped,
                               "ridge_allocation": float(use_ridge),
                               "strategy_weight": r["ridge"] if use_ridge else r[strategy.BASE]})
    for rule, orders in paths.items():
        paths[rule] = compare.policies(prices, orders, (compare.FINAL_RULE,))[compare.FINAL_RULE]
    return paths


def compare_paths(a, b):
    routes = weights = votes = 0
    for x, y in zip(a, b, strict=True):
        if x["target_date"] != y["target_date"]:
            raise ValueError("交易日不一致")
        routes += x["switched"] != y["switched"]
        weights += abs(x["strategy_weight"]-y["strategy_weight"]) > 1e-10
        votes += x[strategy.BASE] != y[strategy.BASE]
    return dict(days=len(a), vote_diff=votes, route_diff=routes, target_diff=weights)


def refit_reference(stage):
    return {(r["period"],r["model"],r["branch"]): r for r in strategy.read(PREVIOUS/f"{stage}_results.csv")}


def verify(stats, ref):
    for k in ("total_return","max_drawdown","order_count","fallback_days","guard_active_days"):
        if abs(float(ref[k])-stats[k]) > 1e-9:
            raise ValueError(f"旧版复现不一致 {k}")


def check_candidates(rows):
    index = {(r["source"],r["rule"],r["period"]): r for r in rows}
    table = []
    for source, rule in product(SOURCES, RULES[1:]):
        def metric(key, p, field):
            return index[source,key,p][field]
        def delta(p, field):
            return metric(rule,p,field)-metric("original",p,field)
        gain = [delta(p,"total_return") for p in ("early","history")]
        risk = [delta(p,"max_drawdown") for p in ("early","history")]
        worst = {k:max(metric(k,y,"max_drawdown") for y in YEARS) for k in ("original",rule)}
        checks = dict(no_lower_net=min(gain)>=-1e-10, some_increase=max(gain)>1e-10,
                      no_worse_risk=max(risk)<=1e-10,
                      worst_year_ok=worst[rule]<=worst["original"]+1e-10,
                      stress_ok=delta("pre_course","stress_net")>=-1e-10)
        table.append(dict(source=source, rule=rule, **checks, passed=all(checks.values())))
    return table


def intervals(prices, pair, period):
    op = {str(p["date"]):p["open"] for p in prices}
    bins = {k:[] for k in product((1,0),repeat=2)}
    for a,b in zip(pair[SINGLE],pair[MEAN],strict=True):
        if a["target_date"] != b["target_date"]:
            raise ValueError("投票日期不一致")
    for a,b,c in zip(pair[SINGLE][:-1],pair[MEAN][:-1],pair[SINGLE][1:],strict=True):
        if a["target_date"] != c["asof_date"]:
            raise ValueError("开盘区间不连续")
        bins[int(a[strategy.BASE]),int(b[strategy.BASE])].append(op[c["target_date"]]/op[a["target_date"]]-1)
    return [dict(period=period, default=x, mean10=y, n=len(v), mean=fmean(v) if v else "",
                 compounded=prod(1+d for d in v)-1, up=sum(d>0 for d in v)) for (x,y),v in bins.items()]


def evaluate(stage):
    OUT.mkdir(exist_ok=True)
    check_history()
    lock = OUT/"history_lock.json"
    if stage == "history":
        write_json(OUT/"protocol.json", protocol())
    else:
        frozen = json.loads(lock.read_text(encoding="utf-8"))
        if frozen["protocol"] != protocol() or any(compare.file_hash(OUT/k)!=v for k,v in frozen["results"].items()):
            raise ValueError("先核对方案与历史结果，再运行考核段")
    periods = HISTORY if stage=="history" else COURSE
    prices, archive = read_inputs(stage)
    close = {str(p["date"]):p["close"] for p in prices}
    raw = load("history") + (load("course") if stage=="course" else [])
    baseline = refit_reference(stage)
    scores, differences, daily, dispersion, overlap, summary = [], [], [], [], [], []
    paths = {}
    for source, members in SOURCES.items():
        signals = rebuilt_records(archive, raw, members, close)
        arms = branches(prices, signals)
        paths[source] = arms
        print(stage,source,flush=True)
        for p, dates in periods.items():
            ref = within(arms["original"], dates)
            for rule, path in arms.items():
                orders = within(path,dates)
                stats = run_period(prices, orders, p, MAIN)
                if rule in ("original","dual_only"):
                    verify(stats, baseline[p,source,MAIN if rule=="original" else "dual_consensus"])
                stress = run_period(prices,orders,p,MAIN,.001) if p not in YEARS else None
                scores.append(dict(period=p,source=source,rule=rule,days=len(orders),**stats,
                                   switches=sum(r["flip"] for r in orders),
                                   stress_net=stress["total_return"] if stress else "",
                                   stress_dd=stress["max_drawdown"] if stress else ""))
                differences.append(dict(period=p, rule=rule, source=source, reference="same_source_original",
                                        **compare_paths(ref,orders)))
                if source in (SINGLE, MEAN) and p in ("pre_course","course"):
                    daily.extend(dict(source=source,rule=rule,date=r["target_date"],asof=r["asof_date"],
                                      review=r["review_asof"],ridge=int(r["switched"]),
                                      guard=int(r["guard_active"]),weight=r["strategy_weight"],
                                      dual=r[strategy.BASE],flip=int(r["flip"])) for r in orders)
    for p,dates in periods.items():
        for rule in RULES:
            per = {src:within(arms[rule],dates) for src,arms in paths.items()}
            differences.append(dict(period=p,rule=rule,source=MEAN,reference="same_rule_default",
                                    **compare_paths(per[SINGLE],per[MEAN])))
            if rule=="original" and p in ("early","history","course"):
                overlap.extend(intervals(prices,per,p))
            pairs = [compare_paths(per[a],per[b]) for a,b in combinations(MEMBERS,2)]
            dispersion.append(dict(period=p,rule=rule,pairs=len(pairs),**{
                k:fmean(r[k]/r["days"] for r in pairs) for k in ("vote_diff","route_diff","target_diff")}))
            current = [r for r in scores if r["rule"]==rule and r["period"]==p]
            seeds = [r for r in current if r["source"] in MEMBERS]
            avg = next(r for r in current if r["source"]==MEAN)
            summary.append(dict(period=p,rule=rule,mean10_beats=sum(avg["total_return"]>r["total_return"]+1e-10 for r in seeds),
                                **{k+"_"+f.__name__:f(r[k] for r in seeds) for f in (min,median,max)
                                   for k in ("total_return","max_drawdown","switches","fallback_days")}))
    tables = dict(metrics=scores, differences=differences, daily=daily, dispersion=dispersion,
                  overlap=overlap, seed_summary=summary)
    if stage=="history":
        tables["checks"] = check_candidates(scores)
    checksum = {}
    for attr,table in tables.items():
        name = f"{stage}_{attr}.csv"
        write_csv(OUT/name,table)
        checksum[name] = compare.file_hash(OUT/name)
    write_json(OUT/f"{stage}_lock.json",dict(protocol=protocol(),results=checksum))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("history","course"),required=True)
    evaluate(parser.parse_args().stage)


if __name__ == "__main__":
    main()
