"""Evaluate factor ablations, vote interactions and matched random timing."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

import compare
import features
import market_data
import strategy
import tcn
from experiments.factor_training import GROUPS, OUT, PHASES, VARIANTS, train_all
from experiments.timing import attribution, monte_carlo
from settings import MARKET, PERIODS, PROJECT_ROOT, TRADING


def phase_rows(records, phase):
    start, end = PERIODS[phase]
    return [r for r in records if start <= r["target_date"] <= end]


def factor_stats(x, close_return, opening):
    """Use features at t-1, close[t]/close[t-1] or open[t+1]/open[t]."""
    targets = {"next_close": (x, close_return), "open_to_open": (x[:-1], np.diff(opening)/opening[:-1])}
    rows = []
    for label, (data, y) in targets.items():
        xy = np.column_stack((data, y))
        ic = np.corrcoef(xy.T)[:-1, -1]
        rank_ic = np.corrcoef(rankdata(xy, axis=0).T)[:-1, -1]
        for name, linear, rank in zip(features.FEATURE_NAMES, ic, rank_ic, strict=True):
            rows.append(dict(label=label, factor=name, n=len(y), ic=linear, rank_ic=rank))
    return rows


def vote_statistics(orders, opening):
    ret = opening[1:] / opening[:-1] - 1
    tcn_vote = np.array([r["tcn_holds"] for r in orders[:-1]])
    utility = np.array([r["utility_holds"] for r in orders[:-1]])
    groups = []
    for a, b in ((False,False), (False,True), (True,False), (True,True)):
        sub = ret[(tcn_vote == a) & (utility == b)]
        groups.append(dict(tcn=int(a), utility=int(b), n=len(sub),
                           mean_return=sub.mean() if len(sub) else None,
                           median_return=np.median(sub) if len(sub) else None,
                           positive_share=np.mean(sub > 0) if len(sub) else None))
    return groups


def ablation(prices, phase, orders, prev_close, actual, forecasts):
    result = []
    for excluded, data in forecasts.items():
        predictions = phase_rows(data, phase)
        trades = []
        for p, order in zip(predictions, orders, strict=True):
            if (p["phase"] != phase or p["excluded"] != excluded or
                    p["target_date"] != order["target_date"] or p["asof_date"] != order["asof_date"] or
                    not p["max_training_label_date"] <= p["fit_asof"] <= p["asof_date"] < p["target_date"]):
                raise ValueError("Forecast dates or provenance do not match")
            vote = int(p["tcn_vote"])
            if vote not in (0, 1) or (excluded == "full" and vote != order["tcn_holds"]):
                raise ValueError("Invalid vote or baseline drift")
            trades.append({**order, "tcn_holds": bool(vote),
                           "strategy_weight": float(vote and order["utility_holds"])})
        score = np.array([float(r["predicted_return"]) for r in predictions])
        if excluded == "full":
            np.testing.assert_allclose(score, [r["predicted_return"] for r in orders], atol=1e-8, rtol=1e-6)
        err = prev_close*(1+score)-actual
        m = compare.audited_run(prices, excluded, trades)["metrics"]
        result.append(dict(phase=phase, excluded=excluded, n=len(score),
                           price_mae=np.abs(err).mean(), price_rmse=np.sqrt(np.mean(err**2)),
                           directional_hit=np.mean((score > 0) == (actual > prev_close)),
                           **{k:m[k] for k in ("total_return", "max_drawdown", "average_open_weight",
                                             "order_count", "sharpe_rf_zero")}))
    for r in result:
        for k in ("price_rmse", "total_return", "max_drawdown"):
            r["difference_vs_full_"+k] = r[k]-result[0][k]
    return result


def evaluate(out):
    prices, _ = market_data.read_prices(PROJECT_ROOT / "data/raw/SZ#399006.txt")
    prices = [r for r in prices if r["date"] <= MARKET.end]
    records = compare.load_inputs(compare.OUT/"input_signals.csv", compare.OUT/"input_manifest.json")
    records = [r for r in records if r["target_date"] <= str(MARKET.end)]
    plans = compare.comparison_plans(prices, records)
    forecasts = {name:strategy.read(out/"predictions"/f"{name}.csv") for name in VARIANTS}
    x = features.build_features(prices)
    index = {str(r["date"]):i for i,r in enumerate(prices)}
    ic, corr, votes, scores, models = [], [], [], [], []
    baseline = {(r["phase"],r["name"]):r for r in strategy.read(compare.OUT/"comparison.csv")}
    for phase in PHASES:
        orders = phase_rows(records, phase)
        first, last = PERIODS[phase]
        days = [r for r in prices if first <= str(r["date"]) <= last]
        if [r["target_date"] for r in orders] != [str(d["date"]) for d in days]:
            raise ValueError("Missing trading sessions")
        asof = [index[r["asof_date"]] for r in orders]
        prev = np.array([prices[i]["close"] for i in asof])
        close, op = (np.array([r[k] for r in days]) for k in ("close","open"))
        ic.extend(dict(phase=phase, **r) for r in factor_stats(x[asof], close/prev-1, op))
        correlations = np.corrcoef(x[asof].T)
        for name, values in zip(features.FEATURE_NAMES, correlations, strict=True):
            corr.append(dict(phase=phase, factor=name, **dict(zip(features.FEATURE_NAMES, values, strict=True))))
        scores.extend(ablation(prices, phase, orders, prev, close, forecasts))
        votes.extend(dict(phase=phase, **r) for r in vote_statistics(orders, op))
        accounts = {}
        for name in ("buy_hold_100", "tcn_only", "utility_only", "dual_consensus", "final_guard"):
            accounts[name] = compare.audited_run(prices, name, phase_rows(plans[name], phase))
            m = accounts[name]["metrics"]
            for k in ("total_return","max_drawdown","order_count","fees_paid"):
                np.testing.assert_allclose(m[k], float(baseline[phase,name][k]), atol=1e-8, rtol=1e-10)
            models.append(dict(phase=phase, **m))
        if phase == "course":
            ref = accounts["final_guard"]
            for field in ("curve","trades"):
                if ref[field] != accounts["dual_consensus"][field]:
                    raise ValueError("Course guard is no longer identical to the dual vote")
            final_orders = phase_rows(plans["final_guard"], phase)
            attribution_summary, trades = attribution(days, final_orders, ref, accounts["buy_hold_100"])
            random, draws = monte_carlo(days, final_orders, ref)
    for name, table in (("factor_ic",ic), ("factor_correlation",corr), ("ablation",scores),
                        ("vote_groups",votes), ("model_comparison",models),
                        ("round_trips",trades), ("random_timing",draws)):
        market_data.write_csv(out/f"{name}.csv",table)
    summary = dict(phases={k:PERIODS[k] for k in PHASES}, groups=GROUPS,
                   scope="Retrospective diagnostics. No model selection. TCN masks only, fixed utility votes.",
                   attribution=attribution_summary, random_timing=random,
                   fee_per_side=TRADING.fee_rate, capital=TRADING.capital,
                   train_window=MARKET.train_window, refit_every=MARKET.refit_every,
                   torch=tcn.torch.__version__, numpy=np.__version__, seed=tcn.SEED,
                   inputs_sha256=compare.file_hash(compare.OUT/"input_signals.csv"),
                   predictions_sha256={name:compare.file_hash(out/"predictions"/f"{name}.csv")
                                       for name in VARIANTS})
    tcn.write_json(out/"summary.json",summary)
    return scores, corr, votes, draws, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--retrain", action="store_true")
    args = parser.parse_args()
    if args.retrain:
        train_all(args.out, args.workers)
    else:
        manifest = json.loads((OUT/"summary.json").read_text(encoding="utf-8"))
        if (manifest["inputs_sha256"] != compare.file_hash(compare.OUT/"input_signals.csv") or
                manifest["groups"] != {k:list(v) for k,v in GROUPS.items()}):
            raise ValueError("Inputs or factor definitions have changed. Re-run with --retrain.")
        for name in VARIANTS:
            if compare.file_hash(OUT/"predictions"/f"{name}.csv") != manifest["predictions_sha256"][name]:
                raise ValueError("Changed forecast archive. Re-run with --retrain.")
            if args.out.resolve() != OUT.resolve():
                (args.out/"predictions").mkdir(parents=True, exist_ok=True)
                shutil.copyfile(OUT/"predictions"/f"{name}.csv", args.out/"predictions"/f"{name}.csv")
    with threadpool_limits(limits=1):
        tables = evaluate(args.out)
    from experiments.evidence_plots import render
    render(args.out, *tables)
    print("Research outputs:", args.out)


if __name__ == "__main__":
    main()
