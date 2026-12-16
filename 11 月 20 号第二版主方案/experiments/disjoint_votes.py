"""Check initialization sensitivity using all disjoint 5-vs-5 splits, never for selection."""
from itertools import combinations
import numpy as np

from experiments.close_ensemble import (
    COURSE, HISTORY, OUT, SEEDS, check_history, load, read_inputs, rebuilt_records, strategy, write_csv,
)


def partitions():
    for others in combinations(SEEDS[1:], len(SEEDS)//2-1):
        left = (SEEDS[0], *others)
        yield left, tuple(n for n in SEEDS if n not in left)


def main():
    check_history()
    prices, records = read_inputs("course")
    close = {str(p["date"]): p["close"] for p in prices}
    raw = load("history")+load("course")
    # All groups share the same environment and other models. No group is ranked by profit.
    def decisions(seeds):
        inputs = rebuilt_records(records, raw, seeds, close)
        path = strategy.plans_for(prices, inputs, (strategy.PRIMARY,))[strategy.PRIMARY]
        return np.asarray([(r["tcn_holds"], r[strategy.BASE], r["switched"]) for r in path], dtype=bool)
    pairs = list(partitions())
    counts = np.zeros((len(records), 3), dtype=int)
    for left, right in pairs:
        counts += decisions(left) != decisions(right)
    rows = []
    for period, (a, b) in {**HISTORY, **COURSE}.items():
        mask = [a <= r["target_date"] <= b for r in records]
        rates = counts[mask].mean(axis=0)/len(pairs)
        rows.append(dict(period=period, n=sum(mask), pairs=len(pairs),
                         tcn=rates[0], dual=rates[1], fallback=rates[2]))
    write_csv(OUT/"disjoint_votes.csv", rows)


if __name__ == "__main__":
    main()
