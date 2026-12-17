"""Compare encoders on the original time splits, with independent shadow accounts."""
import argparse

import numpy as np

import compare
import market_data
import settings
from experiments import architecture_training as training
from experiments.close_ensemble import MAIN, paired_ci, rebuilt_records, within

OUT = training.OUT
PERIODS = {name: settings.PERIODS[name] for name in ("early", "history", "course")}
TRADE_KEYS = ("total_return", "max_drawdown", "order_count", "fees_paid", "average_open_weight",
              "fallback_days", "guard_active_days")


def price_stats(orders, close, *, bootstrap=False, persistence=False):
    prev = np.array([close[r["asof_date"]] for r in orders])
    actual = np.array([close[r["target_date"]] for r in orders])
    predicted = prev if persistence else np.array([r["predicted_close"] for r in orders])
    errors = predicted - actual
    baseline = prev - actual
    rmse = np.sqrt(np.mean(errors**2))
    ci = paired_ci(errors, baseline) if bootstrap and not persistence else ("", "")
    return dict(n=len(orders), mae=np.mean(np.abs(errors)), rmse=rmse,
                direction="" if persistence else np.mean(np.sign(predicted-prev) == np.sign(actual-prev)),
                rmse_delta=rmse-np.sqrt(np.mean(baseline**2)), ci_low=ci[0], ci_high=ci[1])


def evaluate(data, variants, *, include_baseline=False):
    prices, archive, forecasts = data
    close = {str(p["date"]): p["close"] for p in prices}
    summary, daily = [], []
    if include_baseline:
        for period, bounds in PERIODS.items():
            stats = price_stats(within(archive, bounds), close, persistence=True)
            summary.append(dict(period=period, branch="price", model="persistence", seed="", **stats,
                                **dict.fromkeys(TRADE_KEYS, ""), held_days=""))
    for model, seed, members in variants:
        # Reset the price buffer at the same four boundaries as strategy.rebuild.
        # All series have their own monthly decision history, including the warmup.
        signals = rebuilt_records(archive, forecasts, members, close)
        plans = compare.comparison_plans(prices, signals)
        for period, bounds in PERIODS.items():
            stats = price_stats(within(signals, bounds), close, bootstrap=period == "course")
            for branch, key in (("full", MAIN), ("dual", "dual_consensus")):
                orders = within(plans[key], bounds)
                result = compare.audited_run(prices, key, orders)
                metrics = compare.summarize(period, key, orders, result)
                marks = result["curve"][1:]
                held = sum(r["open_weight_after_trade"] > 1e-8 for r in marks)
                summary.append(dict(period=period, branch=branch, model=model, seed=seed, **stats,
                                    **{k: metrics[k] for k in TRADE_KEYS}, held_days=held))
                if period == "course" and branch == "full":
                    for r, m in zip(orders, marks, strict=True):
                        daily.append(dict(model=model, seed=seed, asof_date=r["asof_date"],
                                          target_date=r["target_date"], predicted_close=r["predicted_close"],
                                          price_vote=int(r["tcn_holds"]), utility_vote=int(r["utility_holds"]),
                                          ridge=int(r["switched"]), guard=int(r["guard_active"]),
                                          target_weight=r["strategy_weight"],
                                          open_weight=m["open_weight_after_trade"], equity=m["equity"]))
                    print(f"{model} {seed}: RMSE {stats['rmse']:.2f}, "
                          f"net {metrics['total_return']:.2%}, MDD {metrics['max_drawdown']:.2%}")
    return summary, daily


def singles():
    return [(model, seed, (training.column(model, seed),)) for model, seed in training.JOBS]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrain", action="store_true", help="从原始日线重训全部价格网络")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.retrain:
        training.train(args.workers)
    summary, daily = evaluate(training.load(), singles(), include_baseline=True)
    market_data.write_csv(OUT / "summary.csv", summary)
    market_data.write_csv(OUT / "course_daily.csv", daily)


if __name__ == "__main__":
    main()
