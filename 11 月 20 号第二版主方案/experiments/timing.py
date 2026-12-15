"""Retrospective timing diagnostics for binary open-to-open positions."""
import numpy as np

import backtest
from settings import TRADING

DRAWS = 10_000
SEED = 20261215


def stretches(weights):
    edges = np.diff(np.r_[0, weights, 0].astype(int))
    return np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)


def random_schedules(weights, draws=DRAWS, seed=SEED):
    """Shuffle hold lengths, then uniformly allocate spare flat days into gaps.

    The j-th chosen flat day terminates the j-th holding. All runs are followed
    by at least one flat session, allowing the final sale at the last open.
    """
    w = np.asarray(weights)
    if not len(w) or not np.isin(w, [0, 1]).all() or w[-1] or not w.any():
        raise ValueError("Require a nonempty binary account ending flat at the open")
    starts, ends = stretches(w)
    lengths = ends - starts
    flat = len(w) - int(w.sum())
    rng = np.random.default_rng(seed)
    schedules = np.zeros((draws, len(w)), dtype=np.int8)
    for row in schedules:
        sizes = rng.permutation(lengths)
        separators = np.sort(rng.choice(flat, size=len(sizes), replace=False))
        stops = separators + sizes.cumsum()
        for start, stop in zip(stops - sizes, stops, strict=True):
            row[start:stop] = 1
    return schedules


def binary_metrics(days, schedules):
    """All-in/all-out daily marked equity, including both fees and the cash peak."""
    w = np.asarray(schedules)
    if w.ndim != 2 or w.shape[1] != len(days) or not np.isin(w, [0, 1]).all() or w[:, -1].any():
        raise ValueError("Expected binary positions ending flat")
    op = np.array([d["open"] for d in days])
    close = np.array([d["close"] for d in days])
    prev = np.pad(w[:, :-1], ((0, 0), (1, 0)))
    growth = np.where(prev, op / np.r_[op[0], close[:-1]], 1.0)
    growth *= np.where(w, close / op, 1.0)
    growth *= np.where(w > prev, 1 / (1 + TRADING.fee_rate),
                       np.where(w < prev, 1 - TRADING.fee_rate, 1.0))
    equity = growth.cumprod(axis=1)
    peaks = np.maximum(1, np.maximum.accumulate(equity, axis=1))
    std = growth.std(axis=1, ddof=1)
    sharpe = np.divide((growth-1).mean(axis=1) * np.sqrt(252), std,
                       out=np.zeros(len(w)), where=std > 1e-12)
    return dict(total_return=equity[:, -1]-1, max_drawdown=(1-equity/peaks).max(axis=1),
                sharpe_rf_zero=sharpe)


def monte_carlo(days, orders, reference, draws=DRAWS, seed=SEED):
    w = np.array([r["strategy_weight"] for r in orders])
    schedules = random_schedules(w, draws, seed)
    starts, ends = stretches(w)
    expected = np.sort(ends-starts)
    for row in schedules:
        a, b = stretches(row)
        if not np.array_equal(np.sort(b-a), expected):
            raise ValueError("Holding durations changed")
    sims = binary_metrics(days, schedules)
    # All 10,000 terminal balances must also agree with direct open-to-open compounding.
    market_moves = np.diff(np.log([d["open"] for d in days]))
    by_interval = schedules[:, :-1] @ market_moves - len(starts)*TRADING.roundtrip_log_cost
    np.testing.assert_allclose(np.expm1(by_interval), sims["total_return"], atol=1e-10, rtol=1e-10)
    # Cross-check fast accounting against the full T+1 engine including the real path.
    for i in [None, *np.linspace(0, draws-1, min(10, draws), dtype=int)]:
        if i is None:
            metrics = reference["metrics"]
            check = binary_metrics(days, w[None, :])
            i = 0
        else:
            check = sims
            metrics = backtest.replay(days, orders, {"name":"random", "kind":"forecast_weight"},
                                      override_weights=schedules[i], provenance="ex_post",
                                      capital=TRADING.capital, fee_rate=TRADING.fee_rate,
                                      rebalance_on_weight_change_only=True)["metrics"]
        if metrics["order_count"] != 2*len(starts):
            raise ValueError("Round trip count mismatch")
        for k, values in check.items():
            np.testing.assert_allclose(values[i], metrics[k], rtol=1e-9, atol=1e-10)
    summary = dict(seed=seed, draws=draws, held_sessions=int(w.sum()), orders=2*len(starts),
                   holding_lengths=(ends-starts).tolist(), provenance="ex_post")
    at_least = {}
    for k, sample in sims.items():
        real = reference["metrics"][k]
        better = sample <= real if k == "max_drawdown" else sample >= real
        at_least[k] = better
        count = int(better.sum())
        summary[k] = dict(actual=real, q05_median_q95=np.quantile(sample, [.05,.5,.95]).tolist(),
                          random_at_least_as_good=count, strictly_beaten_share=1-count/draws,
                          corrected_one_sided_tail=(count+1)/(draws+1))
    joint = at_least["total_return"] & at_least["max_drawdown"]
    summary["joint_ge_return_le_drawdown"] = int(joint.sum())
    samples = [dict(draw=i+1, **{k:a[i] for k,a in sims.items()}) for i in range(draws)]
    return summary, samples


def attribution(days, orders, reference, buy_hold):
    """Exact multiplicative attribution using log returns; include the last intraday move."""
    w = np.array([r["strategy_weight"] for r in orders])
    if not np.isin(w, [0, 1]).all() or w[-1]:
        raise ValueError("Course attribution assumes final open is flat and all targets binary")
    op = np.array([d["open"] for d in days])
    moves = np.log(np.r_[op[1:], days[-1]["close"]] / op)
    held = w.astype(bool)
    starts, ends = stretches(w)
    fee = TRADING.roundtrip_log_cost
    summary = dict(held_gains_log=float(moves[held & (moves > 0)].sum()),
                   held_losses_log=float(moves[held & (moves < 0)].sum()),
                   avoided_losses_log=float(-moves[~held & (moves < 0)].sum()),
                   missed_gains_log=float(-moves[~held & (moves > 0)].sum()),
                   extra_cost_log=-(len(starts)-1)*fee)
    net = reference["metrics"]["total_return"]
    benchmark = buy_hold["metrics"]["total_return"]
    excess_log = summary["avoided_losses_log"] + summary["missed_gains_log"] + summary["extra_cost_log"]
    np.testing.assert_allclose([np.expm1(moves[held].sum()-len(starts)*fee), np.expm1(moves.sum()-fee),
                                excess_log], [net, benchmark, np.log1p(net)-np.log1p(benchmark)], atol=1e-10)
    summary.update(net_return=net, buy_hold_return=benchmark, excess_percentage_points=100*(net-benchmark),
                   excess_log=excess_log, fees_paid=reference["metrics"]["fees_paid"])
    trades = []
    for a,b in zip(starts, ends, strict=True):
        trades.append(dict(entry=str(days[a]["date"]), exit=str(days[b]["date"]), sessions=int(b-a),
                           net_return=float(np.expm1(moves[a:b].sum()-fee))))
    ranked = sorted(trades, key=lambda r:r["net_return"], reverse=True)
    for n in (1, 3, 5):
        summary[f"without_best_{n}"] = float(np.prod([1+r["net_return"] for r in ranked[n:]])-1)
    summary["positive_round_trips"] = sum(r["net_return"]>0 for r in trades)
    return summary, trades
