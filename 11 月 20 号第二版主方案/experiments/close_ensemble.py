"""Compare fixed close-return averaging with the published policy, before and after cutoff."""
import argparse
from itertools import groupby
import json
from statistics import fmean, median

import numpy as np

import compare
import settings
import strategy
from experiments.close_seeds import (
    DEFAULT, OUT, SEEDS, load, read_inputs, write_csv, write_json,
)

SINGLE = str(DEFAULT)
MEAN = "mean10"
MAIN = "final_guard"
YEARS = {str(y): (f"{y}-01-01", min(f"{y}-12-31", str(settings.MARKET.training_cutoff)))
         for y in range(2018, 2026)}
HISTORY = {**YEARS, "early": settings.PERIODS["early"], "history": settings.PERIODS["history"],
           "pre_course": (YEARS["2018"][0], YEARS["2025"][1])}
COURSE = {"course": settings.PERIODS["course"]}
MEMBERS = {str(s): (s,) for s in SEEDS}
WITHOUT = {f"omit{s}": tuple(x for x in SEEDS if x != s) for s in SEEDS}
KEYS = ("total_return", "max_drawdown", "order_count", "fees_paid", "average_open_weight",
        "gross_turnover_over_initial_capital", "fallback_days", "guard_active_days",
        "bear_weight_changed_days", "longest_flat_full_sessions")


def within(records, period):
    return [r for r in records if period[0] <= r["target_date"] <= period[1]]


def rebuilt_records(archive, returns, members, close):
    """Reset the TCN buffer only at the original fit-block boundaries, not at New Year."""
    result = []
    for _, group in groupby(returns, key=lambda p: p["block"]):
        forecasts = []
        for p in group:
            value = fmean(float(p[str(seed)]) for seed in members)
            forecasts.append(dict(target_date=p["target_date"], predicted_return=value,
                                  predicted_close=close[p["asof_date"]]*(1+value)))
        result.extend(strategy.weighted_forecasts(forecasts, "buffer"))
    records = []
    for r, prediction in zip(archive, result, strict=True):
        if r["target_date"] != prediction["target_date"]:
            raise ValueError("预测与效用模型日期错位")
        holding = bool(prediction["strategy_weight"])
        rec = {**r, **prediction, "tcn_holds": holding,
               strategy.BASE: float(holding and r["utility_holds"])}
        records.append(rec)
    return records


def run_period(prices, orders, period, branch, slippage=0.):
    result = compare.audited_run(prices, branch, orders, slippage_rate=slippage)
    summary = compare.summarize(period, branch, orders, result)
    return {k: summary[k] for k in KEYS}


def disagreement(panel):
    """Average fraction of different decisions across all unordered pairs, then over dates."""
    arr = np.asarray(panel, dtype=bool)
    n = len(arr)
    if arr.ndim != 2 or n < 2 or arr.shape[1] == 0:
        raise ValueError("需要至少两条非空、等长的投票序列")
    ones = arr.sum(axis=0)
    return float(np.mean(2*ones*(n-ones)/(n*(n-1))))


def stability(decisions, periods):
    rows = []
    for key, dates in periods.items():
        for family, labels in (("single", MEMBERS), ("leave_one_out", WITHOUT)):
            sample = [within(decisions[label], dates) for label in labels]
            row = dict(period=key, family=family, n=len(sample[0]))
            for name, field in (("tcn", "tcn_holds"), ("dual", strategy.BASE), ("fallback", "switched")):
                row[name] = disagreement([[x[field] for x in run] for run in sample])
            rows.append(row)
    return rows


def paired_ci(err, baseline):
    cfg = settings.FORECAST
    n, w = len(err), cfg.bootstrap_block_days
    rng = np.random.default_rng(cfg.bootstrap_seed)
    offsets = rng.integers(n, size=(cfg.bootstrap_draws, (n+w-1)//w))
    index = ((offsets[:, :, None]+np.arange(w)) % n).reshape(cfg.bootstrap_draws, -1)[:, :n]
    def scores(e):
        return np.sqrt(np.mean(e[index]**2, axis=1))
    return np.quantile(scores(err)-scores(baseline), [.025, .975]).tolist()


def price_metrics(decisions, close, periods):
    rows = []
    for key, dates in periods.items():
        for name, scale in ((SINGLE, 0.), (SINGLE, 1.), (MEAN, 1.),
                            (SINGLE, settings.FORECAST.shrink), (MEAN, settings.FORECAST.shrink)):
            entries = within(decisions[name], dates)
            prev = np.array([close[r["asof_date"]] for r in entries])
            actual = np.array([close[r["target_date"]] for r in entries])
            delta = scale*prev*np.array([r["predicted_return"] for r in entries])
            errors = (prev+delta)-actual
            baseline = prev-actual
            rmse = np.sqrt(np.mean(errors**2))
            interval = paired_ci(errors, baseline) if key in ("course", "pre_course") and scale else ("", "")
            rows.append(dict(period=key, model=name if scale else "persistence", scale=scale,
                             n=len(actual), mae=np.abs(errors).mean(), rmse=rmse,
                             direction=np.mean(np.sign(delta)==np.sign(actual-prev)) if scale else "",
                             rmse_delta=rmse-np.sqrt(np.mean(baseline**2)),
                             ci_low=interval[0], ci_high=interval[1]))
    return rows


def decide(scores, sensitivity):
    table = {(r["model"], r["period"]): r for r in scores if r["branch"] == MAIN}
    def at(m, p, k):
        return table[m, p][k]
    def worst(m):
        return max(at(m, y, "max_drawdown") for y in YEARS)
    wins = sum(at(MEAN, y, "total_return") > at(SINGLE, y, "total_return")+1e-12 for y in YEARS)
    rates = {x["family"]: x for x in sensitivity if x["period"] == "pre_course"}
    checks = {"annual_wins_at_least_5": wins >= 5, "worst_drawdown": worst(MEAN) <= worst(SINGLE)+1e-12}
    for period in ("early", "history"):
        checks[period+"_return"] = at(MEAN, period, "total_return") >= at(SINGLE, period, "total_return")-1e-12
        checks[period+"_drawdown"] = at(MEAN, period, "max_drawdown") <= at(SINGLE, period, "max_drawdown")+1e-12
    for key in ("dual", "fallback"):
        checks[key+"_disagreement"] = rates["leave_one_out"][key] <= rates["single"][key]+1e-12
    return dict(annual_wins=wins, checks=checks, historical_candidate=MEAN if all(checks.values()) else SINGLE,
                worst_drawdown={m: worst(m) for m in (SINGLE, MEAN)})


def history_signature():
    return {file.name: compare.file_hash(file) for file in
            [OUT/"history_training.json", OUT/"history_results.csv", OUT/"history_stability.csv",
             settings.PROJECT_ROOT/"experiments/close_ensemble.py"]}


def check_history():
    record = json.loads((OUT/"history_decision.json").read_text(encoding="utf-8"))
    if record["sha256"] != history_signature():
        raise ValueError("历史记录或评估代码已变化，先重新评估历史段")
    return record["historical_candidate"]


def evaluate(stage):
    prices, archive = read_inputs(stage)
    close = {str(p["date"]): p["close"] for p in prices}
    raw = load("history")
    periods = HISTORY
    if stage == "course":
        print("Pre-course choice:", check_history(), flush=True)
        raw.extend(load("course"))
        periods = COURSE
    scores, costs, decisions = [], [], {}
    for label, members in {"archive": (), **MEMBERS, MEAN: SEEDS, **WITHOUT}.items():
        signals = rebuilt_records(archive, raw, members, close) if members else archive
        plans = compare.comparison_plans(prices, signals)
        decisions[label] = plans[MAIN]
        if label == "archive" and any(a["switched"] != b["switched"] for a, b in
                                   zip(archive, plans[MAIN], strict=True)):
            raise ValueError("默认切换路径与归档不一致")
        for period, dates in periods.items():
            branches = (MAIN,) if label in WITHOUT else (MAIN, "dual_consensus", "bear_upgrade")
            for branch in branches:
                orders = within(plans[branch], dates)
                row = dict(period=period, model=label, branch=branch, n=len(orders))
                scores.append({**row, **run_period(prices, orders, period, branch)})
                if label in (MEAN, SINGLE) and branch != "dual_consensus":
                    costs.append({**row, "slippage": .001,
                                  **run_period(prices, orders, period, branch, .001)})
        print(label, flush=True)
    rates = stability(decisions, periods)
    drift = []
    for period, dates in periods.items():
        old = within(decisions["archive"], dates)
        new = within(decisions[SINGLE], dates)
        pairs = list(zip(old, new, strict=True))
        drift.append(dict(period=period, n=len(old),
            max_point_difference=max(abs(a["predicted_close"]-b["predicted_close"]) for a,b in pairs),
            **{k+"_changed": sum(a[k] != b[k] for a,b in pairs)
               for k in ("tcn_holds", strategy.BASE, "switched", "strategy_weight")}))
    write_csv(OUT/f"{stage}_replay_check.csv", drift)
    for key, table in (("results", scores), ("stress", costs), ("stability", rates),
                       ("points", price_metrics(decisions, close, periods))):
        write_csv(OUT/f"{stage}_{key}.csv", table)
    daily = []
    for a, b in zip(decisions[SINGLE], decisions[MEAN], strict=True):
        if a["target_date"] < next(iter(periods.values()))[0]:
            continue
        entry = dict(asof_date=a["asof_date"], target_date=a["target_date"], utility=a["utility_holds"])
        for prefix, rec in (("default", a), ("avg", b)):
            for k in ("predicted_return", "tcn_holds", strategy.BASE, "switched", "strategy_weight"):
                entry[prefix+"_"+k] = rec[k]
        daily.append(entry)
    write_csv(OUT/f"{stage}_decisions.csv", daily)
    if stage == "history":
        decision = {**decide(scores, rates), "sha256": history_signature()}
        write_json(OUT/"history_decision.json", decision)
        print(decision)
    else:
        for r in scores:
            if r["model"] in (SINGLE, MEAN) and r["branch"] == MAIN:
                print(r)
        print("Single seed median:", median(r["total_return"] for r in scores
                                           if r["model"] in MEMBERS and r["branch"] == MAIN))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("history", "course"), required=True)
    evaluate(parser.parse_args().stage)


if __name__ == "__main__":
    main()
