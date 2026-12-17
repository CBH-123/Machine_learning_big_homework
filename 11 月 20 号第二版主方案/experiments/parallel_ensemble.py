"""Compare TCN, Transformer and their equal pre-vote return average."""
from collections import defaultdict
from math import prod
from statistics import median

import market_data
import settings
from experiments import architecture_training as training
from experiments.architecture_comparison import evaluate

OUT = settings.output_dir("parallel_ensemble")
MODELS = ("tcn", "transformer", "parallel")


def variants():
    for seed in training.SEEDS:
        left, right = (training.column(model, seed) for model in MODELS[:2])
        yield "tcn", seed, (left,)
        yield "transformer", seed, (right,)
        yield "parallel", seed, (left, right)


def overlap(daily, prices):
    """Classify actual exposure after the open. The last day has no next open."""
    dates = [str(p["date"]) for p in prices if settings.MARKET.start <= p["date"] <= settings.MARKET.end]
    opens = {str(p["date"]): p["open"] for p in prices}
    books = defaultdict(list)
    for r in daily:
        books[r["model"], r["seed"]].append(r)
    result = []
    for seed in training.SEEDS:
        tcn, parallel = (books[m, seed] for m in ("tcn", "parallel"))
        if any([r["target_date"] for r in book] != dates for book in (tcn, parallel)):
            raise ValueError("Incomplete or misaligned course ledger")
        buckets = {name: [] for name in ("both", "tcn_only", "parallel_only", "neither")}
        for i, (a, b) in enumerate(zip(dates, dates[1:])):
            left, right = (book[i]["open_weight"] > 1e-8 for book in (tcn, parallel))
            group = ("both" if right else "tcn_only") if left else ("parallel_only" if right else "neither")
            buckets[group].append(opens[b] / opens[a])
        for group, returns in buckets.items():
            result.append(dict(seed=seed, group=group, intervals=len(returns),
                               gross_index_return=prod(returns)-1 if returns else ""))
    return result


def main():
    data = training.load()
    summary, daily = evaluate(data, variants())
    groups = overlap(daily, data[0])
    for model in MODELS:
        values = [r["total_return"] for r in summary if r["model"] == model
                  and r["period"] == "course" and r["branch"] == "full"]
        print(f"{model} median: {median(values):.2%}")
    market_data.write_csv(OUT / "summary.csv", summary)
    market_data.write_csv(OUT / "course_daily.csv", [r for r in daily if r["model"] == "parallel"])
    market_data.write_csv(OUT / "course_overlap.csv", groups)


if __name__ == "__main__":
    main()
