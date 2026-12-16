"""Reproduce the training, execution and timing diagnostics without external review files."""
from itertools import product
from math import prod
from statistics import fmean, median

from threadpoolctl import threadpool_limits
import compare
from experiments.close_seeds import OUT, SEEDS, DEFAULT, load, read_inputs, write_csv, write_json
from experiments.holdout_2022 import frozen_signals
import settings
import strategy
import tcn

PERIODS = {k: settings.PERIODS[k] for k in ("early", "history", "course")}


def group_votes(records, opens, name):
    buckets = {pair: [] for pair in product((True, False), repeat=2)}
    for a, b in zip(records, records[1:]):
        if a["target_date"] != b["asof_date"]:
            raise ValueError("相邻交易日错位")
        pair = a["tcn_holds"], a["utility_holds"]
        buckets[pair].append(opens[b["target_date"]]/opens[a["target_date"]]-1)
    return [dict(period=name, tcn=t, utility=u, intervals=len(values),
                 mean_gross_return=fmean(values) if values else "",
                 positive_fraction=fmean(x > 0 for x in values) if values else "")
            for (t, u), values in buckets.items()]


def shift_control(records, opens, name):
    # Diagnostic only: liquidate at the last open. Do not use shifted dates as decisions.
    weights = [bool(r[strategy.BASE]) for r in records[:-1]]
    gross = [opens[b["target_date"]]/opens[a["target_date"]] for a, b in zip(records, records[1:])]
    def buys(seq):
        return sum(w and not prev for w, prev in zip(seq, [False]+seq))
    fee = settings.TRADING.fee_rate
    trips = buys(weights)
    factor = ((1-fee)/(1+fee))**trips
    outcomes = []
    for i in range(len(weights)):
        shifted = weights[i:]+weights[:i]
        if buys(shifted) == trips:
            outcomes.append(factor*prod(g for w, g in zip(shifted, gross) if w)-1)
    return dict(period=name, held=sum(weights), round_trips=trips, original=outcomes[0],
                other_shifts=len(outcomes)-1, median_other=median(outcomes[1:]),
                other_at_least_original=sum(v >= outcomes[0] for v in outcomes[1:]))


def scale_check(records):
    rows = []
    for scale, cutoff in ((1., strategy.ENTRY), (.25, strategy.ENTRY), (.25, strategy.ENTRY*.25)):
        vote = False
        votes = []
        for rec in records:
            score = rec["predicted_return"]*scale
            if score > cutoff:
                vote = True
            elif score <= 0.:
                vote = False
            votes.append(vote)
        rows.append(dict(scale=scale, cutoff=cutoff, tcn_days=sum(votes),
                         changed=sum(v != r["tcn_holds"] for v, r in zip(votes, records)),
                         dual_days=sum(v and r["utility_holds"] for v, r in zip(votes, records))))
    return rows


def frozen_test(prices, archive):
    market = settings.MARKET
    prior = [r for r in archive if r["target_date"] < str(market.start)]
    if tcn.SEED != settings.TCN.seed:
        raise ValueError("冻结对照需要原始默认种子")
    frozen = frozen_signals(prices, prior, market.end, first=market.start)
    results = []
    for mode, data in (("rolling", archive), ("frozen", frozen)):
        plans = compare.comparison_plans(prices, data)
        for name in ("dual_consensus", "final_guard", "bear_upgrade"):
            orders = [r for r in plans[name] if r["target_date"] >= str(market.start)]
            m = compare.audited_run(prices, name, orders)["metrics"]
            results.append(dict(mode=mode, branch=name, fits=len({r["fit_asof"] for r in orders}),
                                last_label=max(r["max_training_label_date"] for r in orders),
                                total_return=m["total_return"], max_drawdown=m["max_drawdown"],
                                trades=m["order_count"]))
    return results


def separate_prices(prices, plans):
    """Publish point estimates separately. Attach forecasts only, never actual closes, to orders."""
    signals = load("history")+load("course")
    close = {str(r["date"]): r["close"] for r in prices}
    forecasts, evaluation = {}, []
    for p in signals:
        a, b = p["asof_date"], p["target_date"]
        original = float(p[str(DEFAULT)])
        mean = fmean(float(p[str(s)]) for s in SEEDS)
        side = dict(mean10_close=close[a]*(1+mean),
                    mean10_shrunk=close[a]*(1+settings.FORECAST.shrink*mean))
        forecasts[b] = side
        if b >= PERIODS["early"][0]:
            evaluation.append(dict(asof_date=a, target_date=b, fit_asof=p["fit_asof"],
                                   last_label=p["max_training_label_date"], persistence=close[a],
                                   default_close=close[a]*(1+original),
                                   default_shrunk=close[a]*(1+settings.FORECAST.shrink*original),
                                   **side, actual_close=close[b]))
    checks = []
    for branch in ("final_guard", "bear_upgrade"):
        for period, (a, b) in {**{str(y): (f"{y}-01-01", f"{y}-12-31")
                                  for y in range(2018, 2027)}, **PERIODS}.items():
            orders = [r for r in plans[branch] if a <= r["target_date"] <= b]
            augmented = [{**r, **forecasts[r["target_date"]]} for r in orders]
            before = compare.audited_run(prices, branch, orders)
            after = compare.audited_run(prices, branch, augmented)
            same = {k+"_identical": before[k] == after[k] for k in ("curve", "trades", "metrics")}
            if not all(same.values()):
                raise ValueError(f"仅添加点位字段造成账本差异 {period} {branch}")
            checks.append(dict(period=period, branch=branch, n=len(orders), first=orders[0]["target_date"],
                               last=orders[-1]["target_date"], **same))
    write_csv(OUT/"point_estimates.csv", evaluation)
    write_csv(OUT/"unchanged_ledger.csv", checks)


def main():
    OUT.mkdir(exist_ok=True)
    prices, records = read_inputs("course")
    opens = {str(p["date"]): p["open"] for p in prices}
    votes, controls = [], []
    for key, (a, b) in PERIODS.items():
        block = [r for r in records if a <= r["target_date"] <= b]
        votes.extend(group_votes(block, opens, key))
        controls.append(shift_control(block, opens, key))
    write_csv(OUT/"vote_groups.csv", votes)
    write_csv(OUT/"timing_control.csv", controls)
    course = [r for r in records if r["target_date"] >= str(settings.MARKET.start)]
    write_csv(OUT/"scale_check.csv", scale_check(course))
    with threadpool_limits(limits=1, user_api="blas"):
        write_csv(OUT/"frozen_control.csv", frozen_test(prices, records))
    plans = compare.comparison_plans(prices, records)
    separate_prices(prices, plans)
    def replay(key, phase):
        a, b = PERIODS[phase]
        orders = [r for r in plans[key] if a <= r["target_date"] <= b]
        return compare.audited_run(prices, key, orders)
    run = replay("final_guard", "course")
    for variant in ("dual_consensus", "adaptive_no_guard", "bear_upgrade"):
        other = replay(variant, "course")
        if run["curve"] != other["curve"] or run["trades"] != other["trades"]:
            raise ValueError("默认种子的考核账本发生变化")
    ratios = []
    trades = run["trades"]
    for buy, sell in zip(trades[::2], trades[1::2], strict=True):
        if (buy["side"], sell["side"]) != ("BUY", "SELL") or buy["date"] >= sell["date"]:
            raise ValueError("开平仓配对失败")
        ratios.append((sell["price"]*sell["units"]-sell["fee"])/(buy["price"]*buy["units"]+buy["fee"]))
    if abs(prod(ratios)-1-run["metrics"]["total_return"]) > 1e-9:
        raise ValueError("逐笔收益与总账不符")
    history = replay("final_guard", "history")["curve"][1:]
    dates = {"2024-09-30", "2024-10-08"}
    def compounded(flag):
        return prod(1+r["daily_return"] for r in history if (r["timestamp"][:10] in dates) == flag)-1
    write_json(OUT/"concentration.json", {
        "first_course_order": trades[0], "profitable_round_trips": sum(q > 1 for q in ratios),
        "round_trips": len(ratios), "course_without_top_5_trips": prod(sorted(ratios)[:-5])-1,
        "history_two_dates": sorted(dates), "history_two_day_return": compounded(True),
        "history_without_two_days": compounded(False), "ex_post_diagnostic_only": True,
    })


if __name__ == "__main__":
    main()
