"""统一复现预测基线、策略消融和交易成本敏感性实验。"""
import argparse
import csv
import json
from datetime import date
from math import isfinite
from pathlib import Path

import features as m
from account import simulate, verify_consensus_ledger
from baselines import RIDGE_ALPHA, prediction_metrics, rolling_ridge, zero_predictions

ROOT = Path(__file__).resolve().parent
FEE_SCENARIOS = (0.0, m.FEE_RATE, 0.001)
COST_SCENARIOS = (*((fee, 0.0) for fee in FEE_SCENARIOS),
                  (m.FEE_RATE, 0.0005), (m.FEE_RATE, 0.001), (0.001, 0.001))
UTILITY_ENTER = 0.55
UTILITY_EXIT = 0.45
PREDICTION_TARGETS = ("close_close", "open_open")
FLOAT_FIELDS = ("strategy_weight", "predicted_close", "predicted_return", "utility_score",
                "ma20", "breadth", "breadth5")
BOOL_FIELDS = ("tcn_holds", "utility_holds", "breadth_trigger")


def load_archived_signals(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        records = list(csv.DictReader(source))
    if not records:
        raise ValueError("归档信号为空")
    for rec in records:
        rec.setdefault("model", "tiny_tcn")
        rec.setdefault("prediction_target", "close_close")
        for key in FLOAT_FIELDS:
            rec[key] = float(rec[key]) if rec[key] else None
        for key in BOOL_FIELDS:
            if rec[key] not in ("True", "False"):
                raise ValueError(f"无效的布尔信号：{key}={rec[key]}")
            rec[key] = rec[key] == "True"
    return records


def buffered_utility_scores(signals, enter=UTILITY_ENTER, exit_=UTILITY_EXIT):
    """空仓需高分进入，持有需低分退出，中间区域沿用上一状态。"""
    if not 0 <= exit_ <= enter <= 1:
        raise ValueError("效用缓冲阈值必须满足 0 <= exit <= enter <= 1")
    state = False
    output = []
    for rec in signals:
        score = rec["utility_score"]
        if score is None or not isfinite(score) or not 0 <= score <= 1:
            raise ValueError("效用分数必须是 [0, 1] 内的有限数")
        if state and score < exit_:
            state = False
        elif not state and score > enter:
            state = True
        output.append(state)
    return output


def strategy_variants(rows, signals):
    """只替换目标仓位，所有方案共用同一账户、费用和成交时点。"""
    prices = {str(row["date"]): row for row in rows}

    def replace(rec, weight):
        return {**rec, "strategy_weight": float(weight)}

    def combined_weight(rec, tcn, utility, trend):
        day, average = rec.get("breadth"), rec.get("breadth5")
        trigger = (tcn != utility and not trend and day is not None and average is not None
                   and day >= .60 and average >= .50)
        return float(tcn) if tcn == utility else .5 if trend or trigger else 0.0

    names = ("buy_hold", "ma20", "tcn_only", "utility_only", "utility_buffered",
             "dual_consensus", "dual_ma20", "full", "full_buffered")
    variants = {name: [] for name in names}
    buffered = buffered_utility_scores(signals)
    for index, rec in enumerate(signals):
        tcn, utility = bool(rec["tcn_holds"]), bool(rec["utility_holds"])
        trend = prices[rec["asof_date"]]["close"] > rec["ma20"]
        variants["buy_hold"].append(replace(rec, 1.0))
        variants["ma20"].append(replace(rec, trend))
        variants["tcn_only"].append(replace(rec, tcn))
        variants["utility_only"].append(replace(rec, utility))
        variants["utility_buffered"].append(replace(rec, buffered[index]))
        variants["dual_consensus"].append(replace(rec, tcn and utility))
        variants["dual_ma20"].append(replace(rec, float(tcn) if tcn == utility else .5 if trend else 0.0))
        variants["full"].append(replace(rec, rec["strategy_weight"]))
        variants["full_buffered"].append(replace(rec, combined_weight(rec, tcn, buffered[index], trend)))
    return variants


def run_strategy_variants(rows, signals, fee_rate=m.FEE_RATE, slippage_rate=0.0):
    output = []
    for name, decisions in strategy_variants(rows, signals).items():
        result = simulate(rows, decisions, fee_rate=fee_rate, slippage_rate=slippage_rate)
        verify_consensus_ledger(rows, decisions, result)
        metrics = result["metrics"]
        metrics["name"] = name
        output.append(metrics)
    benchmark = next(rec["total_return"] for rec in output if rec["name"] == "buy_hold")
    for rec in output:
        rec["excess_return_vs_buy_hold"] = rec["total_return"] - benchmark
    return output


def _cost_result(rows, signals, fee_rate, slippage_rate):
    result = simulate(rows, signals, fee_rate=fee_rate, slippage_rate=slippage_rate)
    verify_consensus_ledger(rows, signals, result)
    metrics = result["metrics"]
    return {key: metrics[key] for key in (
        "fee_rate_each_side", "slippage_rate_each_side", "final_equity", "total_return",
        "max_drawdown", "sharpe_rf_zero", "order_count", "fees_paid")}


def run_fee_sensitivity(rows, signals):
    return [_cost_result(rows, signals, fee_rate, 0.0) for fee_rate in FEE_SCENARIOS]


def run_cost_sensitivity(rows, signals):
    return [_cost_result(rows, signals, fee, slippage) for fee, slippage in COST_SCENARIOS]


def generate_signals(rows, first, last, breadth, target="close_close"):
    from run import decide
    from tcn import rolling
    from utility import utility_decisions

    import torch

    forecasts, _, _ = rolling(rows, first, last, torch.device("cpu"), target=target)
    scores = utility_decisions(rows, first, last)
    return decide(rows, forecasts, scores, breadth)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, default=m.START,
                        help="首个目标交易日，YYYY-MM-DD")
    parser.add_argument("--end", type=date.fromisoformat, default=m.END,
                        help="最后目标交易日，YYYY-MM-DD")
    parser.add_argument("--prediction-target", choices=PREDICTION_TARGETS, default="close_close")
    parser.add_argument("--out", type=Path, default=ROOT / "evaluation_output")
    parser.add_argument("--recompute", action="store_true",
                        help="重新训练 TCN 和效用模型，不读取正式期归档信号")
    args = parser.parse_args()
    if args.end < args.start:
        raise ValueError("结束日期不能早于开始日期")
    if args.prediction_target != "close_close" and not args.recompute:
        raise ValueError("非默认预测标签必须使用 --recompute")

    rows, _ = m.read_prices(ROOT / "data" / "SZ#399006.txt")
    rows = [row for row in rows if row["date"] <= args.end]
    archived = not args.recompute and (args.start, args.end) == (m.START, m.END)
    if archived:
        signals = load_archived_signals(ROOT / "results" / "signals.csv")
        source = "results/signals.csv"
    else:
        import torch
        from run import load_breadth

        torch.set_num_threads(2)
        breadth = load_breadth(ROOT / "data" / "breadth.csv")
        signals = generate_signals(rows, args.start, args.end, breadth, args.prediction_target)
        source = "recomputed"

    target = args.prediction_target
    ridge = rolling_ridge(rows, args.start, args.end, target=target)
    signal_dates = [(rec["asof_date"], rec["target_date"]) for rec in signals]
    if signal_dates != [(rec["asof_date"], rec["target_date"]) for rec in ridge]:
        raise ValueError("基线与策略信号的日期不一致")
    predictions = [prediction_metrics(rows, signals, model="tiny_tcn", target=target),
                   prediction_metrics(rows, zero_predictions(rows, signals, target=target), target=target),
                   prediction_metrics(rows, ridge, target=target)]
    strategies = run_strategy_variants(rows, signals)
    costs = run_cost_sensitivity(rows, signals)

    args.out.mkdir(parents=True, exist_ok=True)
    m.write_csv(args.out / "signals.csv", signals)
    m.write_csv(args.out / "prediction_metrics.csv", predictions)
    m.write_csv(args.out / "ridge_predictions.csv", ridge)
    m.write_csv(args.out / "strategy_metrics.csv", strategies)
    m.write_csv(args.out / "cost_sensitivity.csv", costs)
    summary = {"start": str(args.start), "end": str(args.end), "signal_source": source,
               "prediction_target": target, "label_cutoff": str(args.end), "ridge_alpha": RIDGE_ALPHA,
               "utility_enter": UTILITY_ENTER, "utility_exit": UTILITY_EXIT,
               "cost_scenarios": [{"fee": fee, "slippage": slippage} for fee, slippage in COST_SCENARIOS]}
    (args.out / "experiment.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"prediction_metrics": predictions, "strategy_metrics": strategies,
                      "cost_sensitivity": costs}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
