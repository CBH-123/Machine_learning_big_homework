"""固定第二版模型和保护参数，统一比较基准、单模型与逐层消融。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
from collections import defaultdict
from datetime import datetime
from itertools import groupby
from pathlib import Path
from statistics import fmean, stdev

import backtest
import features
import market_data
import strategy
import tcn
from run import policies
from threadpoolctl import threadpool_limits
from risk import bear_filter
from settings import COMPARISON_PERIODS, TRADING, snapshot

OUT = strategy.ROOT / "unified_comparison"
FINAL_RULE = TRADING.final_guard
CAPITAL = TRADING.capital
NAMES = ("buy_hold_100", "buy_hold_25", "buy_hold_50", "ma20", "tcn_only",
         "utility_only", "dual_consensus", "ridge_only", "adaptive_no_guard", "final_guard", "bear_upgrade")
COSTS = TRADING.cost_scenarios
CACHE_SOURCES = ("data/raw/SZ#399006.txt", "outputs/step16/external_prices.csv",
                 "outputs/step17/new_session.csv", "features.py", "tcn.py", "utility.py",
                 "strategy.py", "backtest.py", "market_data.py", "settings.py")
BOOL_FIELDS = ("tcn_holds", "utility_holds", "switched")
FLOAT_FIELDS = ("both_100", "ridge", "trend", "cash", "predicted_close", "predicted_return",
                "utility_score", "strategy_weight", "profit_score", "ridge_allocation")


def file_hash(path):
    # Git 的 autocrlf 会在 Windows 与 Linux 间转换文本换行；按同一文本内容校验。
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def source_hashes():
    return {name: file_hash(market_data.ROOT / name) for name in CACHE_SOURCES}


def load_inputs(path, manifest_path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["source_sha256"] != source_hashes() or manifest["signals_sha256"] != file_hash(path):
        raise ValueError("归档输入与代码或行情不一致，请运行 compare.py --retrain")
    records = strategy.read(path)
    for rec in records:
        for key in BOOL_FIELDS:
            rec[key] = strategy.vote(rec[key])
        for key in FLOAT_FIELDS:
            rec[key] = float(rec[key]) if rec[key] else None
    return records


def comparison_plans(rows, records):
    """先重建连续影子账户，再固定各对照的仓位，绝不按评估收益选择方案。"""
    if not records:
        raise ValueError("比较信号不能为空")
    index = {str(row["date"]): i for i, row in enumerate(rows)}
    for rec in records:
        i = index[rec["asof_date"]]
        if (i < 19 or index[rec["target_date"]] != i + 1 or
                not rec["max_training_label_date"] <= rec["fit_asof"] <= rec["asof_date"]):
            raise ValueError("比较输入的历史窗口、交易日或训练边界无效")
        if float(rec[strategy.BASE]) != float(bool(rec["tcn_holds"]) and bool(rec["utility_holds"])):
            raise ValueError("双模型仓位与独立投票不一致")
    adaptive = strategy.plans_for(rows, records, (strategy.PRIMARY,))[strategy.PRIMARY]
    protected = policies(rows, adaptive, (FINAL_RULE,))[FINAL_RULE]
    upgraded = bear_filter(rows, protected)
    plans = {name: [] for name in NAMES}
    for rec, guarded, filtered in zip(adaptive, protected, upgraded, strict=True):
        i = index[rec["asof_date"]]
        weights = {
            "buy_hold_100": 1.0, "buy_hold_25": 0.25, "buy_hold_50": 0.5,
            "ma20": float(rows[i]["close"] > fmean(r["close"] for r in rows[i-19:i+1])),
            "tcn_only": float(rec["tcn_holds"]), "utility_only": float(rec["utility_holds"]),
            "dual_consensus": float(rec[strategy.BASE]), "ridge_only": rec["ridge"],
            "adaptive_no_guard": rec["strategy_weight"], "final_guard": guarded["strategy_weight"],
            "bear_upgrade": filtered["strategy_weight"],
        }
        for name, weight in weights.items():
            plans[name].append({**rec, "strategy_weight": weight,
                                "guard_active": bool(guarded["guard_active"]) if name in ("final_guard", "bear_upgrade") else False,
                                "bear_filter_active": bool(filtered["bear_filter_active"]) if name == "bear_upgrade" else False,
                                "bear_base_weight": guarded["strategy_weight"]})
    return plans


def audited_run(rows, name, orders, fee_rate=features.FEE_RATE, slippage_rate=0.0):
    result = backtest.replay(rows, orders, {"name": name, "kind": "forecast_weight"},
                             capital=CAPITAL, fee_rate=fee_rate, slippage_rate=slippage_rate,
                             rebalance_on_weight_change_only=True)
    backtest.verify_consensus_ledger(rows, orders, result)
    return result


def summarize(phase, name, orders, result):
    marks, fills = result["curve"][1:], result["trades"]
    flat = [r["open_weight_after_trade"] <= 1e-8 and r["units"] <= 1e-8 for r in marks]
    daily_returns = [r["daily_return"] for r in marks]
    return {
        "phase": phase, **result["metrics"], "initial_equity": CAPITAL,
        "first_session": orders[0]["target_date"], "last_session": orders[-1]["target_date"],
        "annualized_volatility": stdev(daily_returns) * math.sqrt(252) if len(marks) > 1 else 0.0,
        "flat_after_open_days": sum(r["open_weight_after_trade"] <= 1e-8 for r in marks),
        "flat_full_sessions": sum(flat),
        "longest_flat_full_sessions": max((sum(1 for _ in days) for empty, days in groupby(flat) if empty), default=0),
        "gross_turnover_over_initial_capital": math.fsum(t["units"] * t["price"] for t in fills) / CAPITAL,
        "fallback_days": sum(r["switched"] for r in orders) if name in ("adaptive_no_guard", "final_guard", "bear_upgrade") else 0,
        "guard_active_days": sum(r["guard_active"] for r in orders),
        "bear_filter_active_days": sum(r.get("bear_filter_active", False) for r in orders),
        "bear_weight_changed_days": sum(r.get("bear_filter_active", False) and
                                         abs(r["strategy_weight"]-r["bear_base_weight"]) > 1e-12 for r in orders),
    }


def evaluate(rows, plans, periods=None):
    periods = COMPARISON_PERIODS if periods is None else periods
    comparison, costs, yearly, runs = [], [], [], {}
    for phase, (first, last) in periods.items():
        group = []
        phase_rows = [r for r in rows if str(r["date"]) <= last]
        for name, records in plans.items():
            orders = [r for r in records if first <= r["target_date"] <= last]
            if not orders:
                raise ValueError(f"{phase}/{name} 没有可比较的交易日")
            expected = [str(r["date"]) for r in phase_rows if first <= str(r["date"]) <= last]
            if [r["target_date"] for r in orders] != expected:
                raise ValueError(f"{phase}/{name} 的交易日不完整")
            result = audited_run(phase_rows, name, orders)
            runs[phase, name] = result
            group.append(summarize(phase, name, orders, result))
            by_year = defaultdict(list)
            for mark in result["curve"][1:]:
                by_year[mark["timestamp"][:4]].append(math.log1p(mark["daily_return"]))
            yearly.extend({"phase": phase, "name": name, "year": year,
                           "total_return": math.expm1(math.fsum(values))}
                          for year, values in by_year.items())
            for fee, slippage in COSTS:
                scenario = result if (fee, slippage) == (features.FEE_RATE, 0.0) else audited_run(
                    phase_rows, name, orders, fee, slippage)
                costs.append({"phase": phase, **scenario["metrics"]})
        buy_hold = next(r["total_return"] for r in group if r["name"] == "buy_hold_100")
        low_hold = {r["name"]: r["total_return"] for r in group}
        for rec in group:
            rec["excess_return_vs_buy_hold"] = rec["total_return"] - buy_hold
            rec["excess_return_vs_buy_hold_25"] = rec["total_return"] - low_hold["buy_hold_25"]
            rec["excess_return_vs_buy_hold_50"] = rec["total_return"] - low_hold["buy_hold_50"]
        comparison.extend(group)
    return comparison, costs, yearly, runs


def verify_reference(comparison):
    """保持既有主方案的所有区间结果，新增实验不回头挑选或替换策略。"""
    reference = {r["phase"]: r for r in strategy.read(strategy.ROOT / "step43_drawdown_jump/retrained.csv")
                 if r["name"] == FINAL_RULE}
    bear_reference = {r["period"]: r for r in strategy.read(strategy.ROOT / "bear_repair_revision/bear_upgrade_comparison.csv")}
    for rec in comparison:
        if rec["name"] == "final_guard" and rec["phase"] in reference:
            for key in ("total_return", "max_drawdown", "order_count", "fees_paid"):
                if not math.isclose(rec[key], float(reference[rec["phase"]][key]), rel_tol=1e-9, abs_tol=1e-7):
                    raise ValueError(f"主方案参考结果不一致：{rec['phase']}/{key}")
        if rec["name"] == "bear_upgrade" and rec["phase"] in bear_reference:
            for key, source in (("total_return", "new_return"), ("max_drawdown", "new_mdd")):
                if not math.isclose(rec[key], float(bear_reference[rec["phase"]][source]), rel_tol=1e-9, abs_tol=1e-7):
                    raise ValueError(f"熊市版参考结果不一致：{rec['phase']}/{key}")


def plot_comparison(out, runs, periods=("early", "history", "course"), filename="comparison.png"):
    os.environ.setdefault("MPLCONFIGDIR", str(market_data.ROOT / ".cache/matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    traces = (("buy_hold_100", "Buy & hold 100%", "#888888", "-"),
              ("buy_hold_25", "Buy & hold 25%", "#c18b35", ":"),
              ("dual_consensus", "Dual consensus", "#218b78", "-"),
              ("adaptive_no_guard", "Adaptive, no guard", "#3978b5", "-"),
              ("final_guard", "Final guard", "#a74968", "--"),
              ("bear_upgrade", "Bear filter", "#6b42a0", "-"))
    fig, axes = plt.subplots(2, len(periods), figsize=(13, 6.8), layout="constrained")
    for col, phase in enumerate(periods):
        for name, label, color, style in traces:
            marks = runs[phase, name]["curve"]
            dates = [datetime.fromisoformat(r["timestamp"]) for r in marks]
            axes[0, col].plot(dates, [r["equity"] / CAPITAL - 1 for r in marks],
                              label=label, color=color, ls=style, lw=1.2)
            axes[1, col].plot(dates, [r["drawdown"] for r in marks], color=color, ls=style, lw=1.2)
        axes[0, col].set_title({"early": "2018-2022", "history": "2023 to 2025-10-09",
                                "course": "Course evaluation period", "2018": "2018 bear market",
                                "2022": "2022 bear market"}[phase])
        for ax in axes[:, col]:
            ax.yaxis.set_major_formatter(PercentFormatter(1.0))
            ax.grid(alpha=0.2)
            ax.tick_params(axis="x", labelrotation=25, labelsize=8)
    axes[0, 0].set_ylabel("Net cumulative return")
    axes[1, 0].set_ylabel("Drawdown at daily close")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(out / filename, dpi=170, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--retrain", action="store_true", help="从原始行情重新训练，更新带单模型投票的归档输入")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    prices, _ = market_data.read_prices(market_data.ROOT / "data/raw/SZ#399006.txt")
    rows = strategy.extension(prices)
    runtime = {"python": platform.python_version(), "numpy": tcn.np.__version__,
               "torch": tcn.torch.__version__}
    if args.retrain:
        tcn.torch.set_num_threads(2)
        tcn.torch.use_deterministic_algorithms(True)
        records = strategy.rebuild(rows, rows[-1]["date"])[strategy.PRIMARY]
        input_path = out / "input_signals.csv"
        market_data.write_csv(input_path, records)
        tcn.write_json(out / "input_manifest.json", {"source_sha256": source_hashes(),
                       "signals_sha256": file_hash(input_path), "training_runtime": runtime,
                       "hash_normalization": "CRLF to LF before SHA-256"})
    else:
        input_path = OUT / "input_signals.csv"
        records = load_inputs(input_path, OUT / "input_manifest.json")
    plans = comparison_plans(rows, records)
    comparison, costs, yearly, runs = evaluate(rows, plans)
    verify_reference(comparison)
    for name, records_out in (("comparison", comparison), ("cost_sensitivity", costs), ("yearly", yearly)):
        market_data.write_csv(out / f"{name}.csv", records_out)
    trade_fields = ("date", "time", "side", "units", "price", "fee", "signal_asof", "provenance")
    for (phase, name), result in runs.items():
        for field, suffix in (("curve", "daily"), ("trades", "trades")):
            market_data.write_csv(out / "ledgers" / f"{phase}_{name}_{suffix}.csv", result[field],
                                 fields=trade_fields if field == "trades" else None)
    plot_comparison(out, runs)
    plot_comparison(out, runs, ("2018", "2022"), "bear_market_comparison.png")
    tcn.write_json(out / "experiment.json", {
        "signal_source": "retrained" if args.retrain else "archived", "runtime": runtime,
        "input_signals_sha256": file_hash(input_path), "source_sha256": source_hashes(),
        "comparison_code_sha256": file_hash(Path(__file__)),
        "guard_code_sha256": file_hash(market_data.ROOT / "run.py"),
        "risk_code_sha256": file_hash(market_data.ROOT / "risk.py"), "configuration": snapshot(),
        "periods": COMPARISON_PERIODS, "strategies": NAMES, "fixed_guard": FINAL_RULE,
        "capital": CAPITAL, "fee_rate_each_side": features.FEE_RATE, "slippage_rate_each_side": 0.0,
        "cost_scenarios": [{"fee": fee, "slippage": slip} for fee, slip in COSTS],
        "execution": "Previous-close signal, next open; T+1; rebalance only when target changes; final close liquidation.",
        "accounts": "Each period starts in cash. Policy shadow accounts remain continuous from 2016. Yearly rows do not reset accounts.",
        "low_exposure_baseline": "25%/50% initial target; hold shares and cash thereafter, allowing weight to drift. No ex-post exposure matching.",
        "turnover": "Sum of buy and sell executed notionals divided by initial capital.",
        "cost_control": "Freeze all model votes, switching and guard decisions at standard costs; vary execution costs only.",
        "scope": "Separate cash-start accounts; development/check_2025 overlap history and 2018/2022 overlap early.",
        "post_hoc": "All periods have already been viewed. These are diagnostic comparisons, not new blind tests; no strategy selection is performed.",
    })
    for rec in comparison:
        if rec["phase"] == "course":
            print(f"{rec['name']:20s} return={rec['total_return']:.2%} drawdown={rec['max_drawdown']:.2%} "
                  f"exposure={rec['average_open_weight']:.2%} flat={rec['flat_after_open_days']}")


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
