"""Re-fit the original close TCN on all 20 schedules. Diagnostic only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from math import sqrt
from statistics import fmean, median

from threadpoolctl import threadpool_limits

import compare
import settings
import strategy
import tcn
from experiments.close_seeds import read_inputs, write_csv, write_json

OUT = settings.output_dir("switch_review")


def refit(offset):
    if tcn.SEED != 2026 or settings.MARKET.refit_every != 20:
        raise ValueError("归档复核需要原始种子和训练间隔")
    tcn.torch.set_num_threads(2)
    tcn.torch.use_deterministic_algorithms(True)
    prices, archive = read_inputs("course")
    first = next(i for i, p in enumerate(prices) if p["date"] == settings.MARKET.start)
    n = len(prices)-first
    records = archive[:-n]
    with threadpool_limits(limits=1, user_api="blas"):
        pred, fits, _ = tcn.rolling(prices, prices[first-offset]["date"], settings.MARKET.end,
                                  tcn.torch.device("cpu"))
    votes = strategy.weighted_forecasts(pred[offset:], "buffer")
    changed, errors = 0, []
    for r, v, p in zip(archive[-n:], votes, prices[first:], strict=True):
        if not (r["target_date"] == v["target_date"] == str(p["date"]) and
                v["max_training_label_date"] <= v["fit_asof"] <= v["asof_date"] == r["asof_date"]):
            raise ValueError("信号时间不一致")
        hold = bool(v["strategy_weight"])
        changed += hold != r["tcn_holds"]
        errors.append((v["predicted_close"]-p["close"])**2)
        records.append({**r, "predicted_close": v["predicted_close"], "predicted_return": v["predicted_return"],
                        "fit_asof": max(r["fit_asof"], v["fit_asof"]),
                        "max_training_label_date": max(r["max_training_label_date"], v["max_training_label_date"]),
                        "tcn_holds": hold, strategy.BASE: float(hold and r["utility_holds"])})
    orders = compare.comparison_plans(prices, records)["final_guard"][-n:]
    m = compare.audited_run(prices, "final_guard", orders)["metrics"]
    if not offset and (changed or abs(m["total_return"]-.40684411271)>1e-8):
        raise ValueError("原始日程与归档不一致")
    return dict(offset=offset, first_fit=fits[0]["fit_asof"], changed_votes=changed,
                fallback_days=sum(r["switched"] for r in orders), trades=m["order_count"],
                exposure=m["average_open_weight"], rmse=sqrt(fmean(errors)),
                net=m["total_return"], drawdown=m["max_drawdown"], fits=len(fits))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    run(parser.parse_args().workers)


def run(workers):
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(refit, range(20)))
    write_csv(OUT/"refit_offsets.csv", rows)
    summary = {}
    for k in ("net", "drawdown", "rmse"):
        values = [r[k] for r in rows]
        summary[k] = [min(values), median(values), max(values)]
    write_json(OUT/"refit_range.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
