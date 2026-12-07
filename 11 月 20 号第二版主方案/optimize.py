"""先冻结历史选择，再评价研究候选；不按考核期收益更换既有主方案。"""
from __future__ import annotations

import argparse
import json
import math
import os
from datetime import date, datetime
from pathlib import Path
from statistics import fmean, median

import backtest
import compare
import features
import market_data
import predictors
import strategy
import tcn
from threadpoolctl import threadpool_limits

OUT = strategy.ROOT / "model_optimization"
FIRST = date(2018, 1, 1)
CUTOFF = date(2025, 10, 9)
DEV_YEARS = tuple(range(2018, 2023))
ENTRIES = (0.001, 0.002)
PROTOCOL = {
    "models": predictors.CONFIG, "entries": ENTRIES, "exit": 0.0,
    "relative_windows": (252, 504), "development_years": DEV_YEARS,
    "selection": "Highest median yearly Sharpe among >=3 profitable development years, worst yearly drawdown <=30%, mean yearly exposure 10%-90%. Tie: higher full development return, lower turnover. Incumbent wins score ties and remains fallback.",
    "history_check": ("2023-01-01", "2025-10-09"),
    "formal_evaluation": ("2025-10-10", "2026-10-23"),
    "formal_refit": "Refit on first formal signal date, then every 20 trading sessions using mature labels only.",
    "rolling_stability": "252-session independent accounts, stride 126; overlapping windows are not independent samples.",
    "post_hoc": "All periods were previously viewed. These are retrospective research comparisons, not new blind tests. No formal-period model/threshold/seed selection.",
}


def fingerprint():
    files = ("predictors.py", "optimize.py", "features.py", "tcn.py", "strategy.py",
             "utility.py", "backtest.py", "run.py", "data/raw/SZ#399006.txt",
             "settings.py", "compare.py", "risk.py",
             "outputs/unified_comparison/input_signals.csv")
    return {name: compare.file_hash(market_data.ROOT / name) for name in files}


def load_forecasts(path):
    records = strategy.read(path)
    for rec in records:
        for name in predictors.MODELS:
            rec[name] = float(rec[name])
        rec["label_end_date"] = rec["label_end_date"] or None
    return records


def relative_plans(rows, records, window):
    """月初只比较前一收盘已实现的两套影子账户收益。"""
    returns = {}
    for name, key in (("dual", strategy.BASE), ("ridge", "ridge")):
        orders = [{**r, "strategy_weight": r[key]} for r in records]
        run = backtest.replay(rows, orders, {"name": name, "kind": "forecast_weight"},
                              rebalance_on_weight_change_only=True, liquidate_at_end=False)
        backtest.verify_consensus_ledger(rows, orders, run, liquidate_at_end=False)
        returns[name] = [math.log1p(r["daily_return"]) for r in run["curve"][1:]]
    use_dual = False
    output = []
    for i, rec in enumerate(records):
        if i == 0 or records[i-1]["target_date"][:7] != rec["target_date"][:7]:
            use_dual = (i >= window and math.fsum(returns["dual"][i-window:i]) >
                        math.fsum(returns["ridge"][i-window:i]))
        output.append({**rec, "strategy_weight": rec[strategy.BASE] if use_dual else rec["ridge"],
                       "guard_active": False})
    return output


def candidate_plans(rows, records, forecasts):
    original = compare.comparison_plans(rows, records)
    plans = {"incumbent": original["final_guard"]}
    for window in PROTOCOL["relative_windows"]:
        plans[f"relative_{window}"] = relative_plans(rows, records, window)
    for model in predictors.SELECTABLE_MODELS:
        for entry in ENTRIES:
            holding = False
            name = f"{model}_entry{int(entry*10000):02d}"
            plans[name] = []
            for rec in forecasts:
                if rec[model] > entry:
                    holding = True
                elif rec[model] <= 0:
                    holding = False
                plans[name].append({**rec, "strategy_weight": float(holding), "guard_active": False})
    return plans, original


def period_run(rows, name, records, first, last):
    first, last = str(first), str(last)
    phase_rows = [r for r in rows if str(r["date"]) <= last]
    orders = [r for r in records if first <= r["target_date"] <= last]
    expected = [str(r["date"]) for r in phase_rows if first <= str(r["date"]) <= last]
    if not orders or [r["target_date"] for r in orders] != expected:
        raise ValueError(f"{name} 的评价日期不完整")
    result = compare.audited_run(phase_rows, name, orders)
    metrics = {**result["metrics"], "first_session": expected[0], "last_session": expected[-1],
               "gross_turnover_over_initial_capital": math.fsum(t["units"]*t["price"] for t in result["trades"])/compare.CAPITAL}
    return metrics, result


def choose_candidate(development, totals):
    grouped = {}
    for rec in development:
        if int(rec["year"]) not in DEV_YEARS:
            raise ValueError("选择器禁止使用开发年度以外的数据")
        grouped.setdefault(rec["candidate"], []).append(rec)
    ranking = []
    for name, values in grouped.items():
        if sorted(int(v["year"]) for v in values) != list(DEV_YEARS):
            raise ValueError("选择器需要完整的五个开发年度")
        wins = sum(v["total_return"] > 0 for v in values)
        worst = max(v["max_drawdown"] for v in values)
        exposure = fmean(v["average_open_weight"] for v in values)
        ranking.append({"candidate": name, "dev_score": median(v["sharpe_rf_zero"] for v in values),
                        "positive_years": wins, "worst_year_drawdown": worst,
                        "mean_year_exposure": exposure, "eligible": wins >= 3 and worst <= .30 and .1 <= exposure <= .9,
                        "development_return": totals[name]["total_return"],
                        "development_turnover": totals[name]["gross_turnover_over_initial_capital"]})
    incumbent = next(r for r in ranking if r["candidate"] == "incumbent")
    eligible = [r for r in ranking if r["eligible"] and r["dev_score"] > incumbent["dev_score"] + 1e-12]
    selected = max(eligible, key=lambda r: (r["dev_score"], r["development_return"],
                                            -r["development_turnover"]), default=incumbent)
    return selected["candidate"], sorted(ranking, key=lambda r: r["dev_score"], reverse=True)


def rolling_checks(rows, plans, selected):
    sessions = [str(r["date"]) for r in rows if FIRST <= r["date"] <= CUTOFF]
    output = []
    for start in range(0, len(sessions)-251, 126):
        first, last = sessions[start], sessions[start+251]
        for name in dict.fromkeys(("incumbent", selected)):
            metrics, _ = period_run(rows, name, plans[name], first, last)
            output.append({"window": start//126+1, "candidate": name, **metrics})
    return output


def seed_checks(rows, forecasts):
    output = []
    for model in [*(f"tcn_{seed}" for seed in predictors.SEEDS), "tcn_ensemble"]:
        state = False
        orders = []
        for rec in forecasts:
            if rec[model] > .001:
                state = True
            elif rec[model] <= 0:
                state = False
            orders.append({**rec, "strategy_weight": float(state)})
        for phase, first, last in (("development", FIRST, date(2022,12,31)),
                                   ("history_check", date(2023,1,1), CUTOFF)):
            metrics, _ = period_run(rows, model, orders, first, last)
            output.append({"phase": phase, "model": model, **metrics})
    return output


def save_csv(out, name, records):
    market_data.write_csv(out / f"{name}.csv", records)


def select(rows, records, out):
    # 在训练前保存协议；不会根据后续结果扩大搜索空间。
    tcn.write_json(out / "protocol.json", PROTOCOL)
    forecasts = predictors.rolling_predictions(rows, FIRST, CUTOFF)
    save_csv(out, "history_predictions", forecasts)
    plans, _ = candidate_plans(rows, records, forecasts)
    development = []
    totals = {}
    for name, orders in plans.items():
        for year in DEV_YEARS:
            metrics, _ = period_run(rows, name, orders, date(year,1,1), date(year,12,31))
            development.append({"candidate": name, "year": year, **metrics})
        totals[name], _ = period_run(rows, name, orders, FIRST, date(2022,12,31))
    selected, ranking = choose_candidate(development, totals)
    save_csv(out, "development_metrics", development)
    save_csv(out, "selection_table", ranking)
    tcn.write_json(out / "selection.json", {"selected": selected, "protocol": PROTOCOL,
                   "source_sha256": fingerprint(), "history_predictions_sha256": compare.file_hash(out / "history_predictions.csv"),
                   "selection_end": "2022-12-31", "evaluation_cutoff": str(CUTOFF)})
    checks = []
    for name, orders in plans.items():
        metrics, _ = period_run(rows, name, orders, date(2023,1,1), CUTOFF)
        checks.append({"candidate": name, **metrics})
    save_csv(out, "history_check", checks)
    save_csv(out, "rolling_stability", rolling_checks(rows, plans, selected))
    save_csv(out, "seed_stability", seed_checks(rows, forecasts))
    metrics = []
    for phase, first, last in (("development", FIRST, date(2022,12,31)),
                               ("history_check", date(2023,1,1), CUTOFF)):
        metrics.extend({"phase": phase, **r} for r in predictors.prediction_metrics(rows, forecasts, first, last))
    save_csv(out, "prediction_metrics_history", metrics)
    print("LOCKED_SELECTION", selected, flush=True)


def evaluate(rows, records, out):
    lock = json.loads((out / "selection.json").read_text(encoding="utf-8"))
    if (lock["source_sha256"] != fingerprint() or
            lock["history_predictions_sha256"] != compare.file_hash(out / "history_predictions.csv")):
        raise ValueError("代码或历史输入已变更，必须重新运行 --stage select")
    selected = lock["selected"]
    history = load_forecasts(out / "history_predictions.csv")
    formal = predictors.rolling_predictions(rows, market_data.START, market_data.END)
    save_csv(out, "formal_predictions", formal)
    forecasts = history + formal
    plans, original = candidate_plans(rows, records, forecasts)
    baselines = {name: original[name] for name in ("buy_hold_100", "buy_hold_25", "dual_consensus", "ridge_only")}
    baselines.update({name: plans[name] for name in dict.fromkeys(("incumbent", selected))})
    metrics, costs, runs = [], [], {}
    for phase, first, last in (("development", FIRST, date(2022,12,31)),
                               ("history_check", date(2023,1,1), CUTOFF),
                               ("course", market_data.START, market_data.END)):
        for name, orders in baselines.items():
            rec, run = period_run(rows, name, orders, first, last)
            metrics.append({"phase": phase, "candidate": name, **rec})
            runs[phase, name] = run
            if phase == "course" and name == selected:
                save_csv(out, "selected_signals", [r for r in orders if str(first) <= r["target_date"] <= str(last)])
                save_csv(out, "selected_daily", run["curve"])
                market_data.write_csv(out / "selected_trades.csv", run["trades"],
                                      fields=("date", "time", "side", "units", "price", "fee", "signal_asof", "provenance"))
            if name in ("incumbent", selected):
                active = [r for r in orders if str(first) <= r["target_date"] <= str(last)]
                phase_rows = [r for r in rows if r["date"] <= last]
                for fee, slip in compare.COSTS:
                    scenario = compare.audited_run(phase_rows, name, active, fee, slip)
                    costs.append({"phase": phase, "candidate": name, **scenario["metrics"]})
    save_csv(out, "final_comparison", metrics)
    save_csv(out, "cost_sensitivity", costs)
    prediction_metrics = strategy.read(out / "prediction_metrics_history.csv")
    prediction_metrics.extend({"phase": "course", **r} for r in predictors.prediction_metrics(
        rows, formal, market_data.START, market_data.END))
    save_csv(out, "prediction_metrics", prediction_metrics)
    plot_results(out, runs, selected, prediction_metrics)
    tcn.write_json(out / "evaluation.json", {"selected": selected, "selection_sha256": compare.file_hash(out / "selection.json"),
                   "source_sha256": fingerprint(), "formal_predictions_sha256": compare.file_hash(out / "formal_predictions.csv"),
                   "training_runtime": {"torch": tcn.torch.__version__, "numpy": tcn.np.__version__},
                   "post_hoc": PROTOCOL["post_hoc"], "main_strategy_automatically_replaced": False})
    for rec in metrics:
        if rec["candidate"] in ("incumbent", selected):
            print(rec["phase"], rec["candidate"], "return", round(rec["total_return"]*100,3),
                  "drawdown", round(rec["max_drawdown"]*100,3), flush=True)


def plot_results(out, runs, selected, metrics):
    os.environ.setdefault("MPLCONFIGDIR", str(market_data.ROOT / ".cache/matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter
    fig, axes = plt.subplots(2, 3, figsize=(12,6.6), layout="constrained")
    traces = {"incumbent": "#3978b5"}
    if selected != "incumbent":
        traces[selected] = "#a74968"
    for col, phase in enumerate(("development", "history_check", "course")):
        for name, color in traces.items():
            run = runs[phase, name]
            times = [datetime.fromisoformat(r["timestamp"]) for r in run["curve"]]
            axes[0,col].plot(times, [r["equity"]/compare.CAPITAL-1 for r in run["curve"]], label=name, color=color)
            axes[1,col].plot(times, [r["drawdown"] for r in run["curve"]], color=color)
        axes[0,col].set_title(phase)
        for ax in axes[:,col]:
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.tick_params(axis="x", rotation=25, labelsize=8)
            ax.grid(alpha=.2)
    axes[0,0].set_ylabel("Net return")
    axes[1,0].set_ylabel("Daily-close drawdown")
    axes[0,0].legend(fontsize=8)
    fig.savefig(out / "strategy_comparison.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1,3,figsize=(12,3.6),layout="constrained")
    names = ("zero_return", *predictors.SELECTABLE_MODELS)
    for ax, phase in zip(axes, ("development", "history_check", "course")):
        values = {r["model"]: float(r["return_rmse"]) for r in metrics if r["phase"] == phase}
        ax.bar(names, [values[n] for n in names], color=["#888888", *(["#3978b5"]*5)])
        ax.set_title(phase)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.tick_params(axis="x", rotation=50, labelsize=8)
    axes[0].set_ylabel("Open-to-open return RMSE")
    fig.savefig(out / "prediction_errors.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("select", "evaluate"), required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tcn.torch.set_num_threads(2)
    tcn.torch.use_deterministic_algorithms(True)
    prices, _ = market_data.read_prices(market_data.ROOT / "data/raw/SZ#399006.txt")
    cutoff = CUTOFF if args.stage == "select" else market_data.END
    rows = [r for r in prices if r["date"] <= cutoff]
    records = compare.load_inputs(compare.OUT / "input_signals.csv", compare.OUT / "input_manifest.json")
    records = [r for r in records if r["target_date"] <= str(cutoff)]
    # 先初始化 PyTorch 线程，再限制本次计算用到的 BLAS/OpenMP 线程。
    with threadpool_limits(limits=2):
        (select if args.stage == "select" else evaluate)(rows, records, args.out)


if __name__ == "__main__":
    main()
