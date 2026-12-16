"""Factorial ablation: change the vote source and the monthly switch source separately."""
from itertools import product
from math import isclose

import compare
import strategy
from experiments.close_ensemble import (
    COURSE, HISTORY, MAIN, MEAN, OUT, SEEDS, SINGLE, DEFAULT, check_history, load,
    read_inputs, rebuilt_records, run_period, within, write_csv,
)


def cross_path(votes, gate):
    """Use the other path's monthly decision, keeping the current votes even in protection."""
    combined = []
    for v, g in zip(votes, gate, strict=True):
        if v["target_date"] != g["target_date"] or g["review_asof"] > v["asof_date"]:
            raise ValueError("月度切换与投票时点不一致")
        if v["ridge"] != g["ridge"] or v["utility_holds"] != g["utility_holds"]:
            raise ValueError("效用模型或备用票发生变化")
        weight = v["ridge"] if g["switched"] else v[strategy.BASE]
        switch = {k: g[k] for k in ("switched", "review_asof", "ridge_allocation", "profit_score")}
        combined.append({**v, **switch, "strategy_weight": weight})
    return combined


def effects(square):
    # Average marginal differences over the two possible replacement orders.
    a, b = square[SINGLE, SINGLE], square[MEAN, SINGLE]
    c, d = square[SINGLE, MEAN], square[MEAN, MEAN]
    return {"net_change": d-a, "vote_change": ((b-a)+(d-c))/2,
            "switch_change": ((c-a)+(d-b))/2}


def main():
    check_history()
    prices, archive = read_inputs("course")
    close = {str(r["date"]): r["close"] for r in prices}
    raw = load("history")+load("course")
    signals = {}
    for label, members in ((SINGLE, (DEFAULT,)), (MEAN, SEEDS)):
        records = rebuilt_records(archive, raw, members, close)
        signals[label] = strategy.plans_for(prices, records, (strategy.PRIMARY,))[strategy.PRIMARY]
    table = []
    scores = {**HISTORY, **COURSE}
    reference = {(r["period"], r["model"]): r for name in ("history", "course")
                 for r in strategy.read(OUT/f"{name}_results.csv") if r["branch"] == MAIN}
    for v, g in product(signals, repeat=2):
        orders = cross_path(signals[v], signals[g])
        guarded = compare.policies(prices, orders, (compare.FINAL_RULE,))[compare.FINAL_RULE]
        for period, dates in scores.items():
            stats = run_period(prices, within(guarded, dates), period, MAIN)
            if v == g and any(not isclose(stats[k], float(reference[period, v][k]), abs_tol=1e-10)
                              for k in ("total_return", "max_drawdown", "fallback_days")):
                raise ValueError("交叉消融未复原原始账本")
            table.append(dict(period=period, vote=v, switch=g, **stats))
    summary = []
    for period in scores:
        for field in ("total_return", "max_drawdown"):
            square = {(r["vote"], r["switch"]): r[field] for r in table if r["period"] == period}
            summary.append(dict(period=period, metric=field, **effects(square)))
    write_csv(OUT/"crossed_policies.csv", table)
    write_csv(OUT/"switch_attribution.csv", summary)


if __name__ == "__main__":
    main()
