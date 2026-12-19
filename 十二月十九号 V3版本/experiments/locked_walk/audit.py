"""最终评估。仅处理已冻结策略生成的预测，不打开其他方案的考核业绩。"""
from collections import defaultdict
import math

import numpy as np

import backtest
from experiments.overnight_reversal import account, diagnostics, execution, market
from . import data, freeze, learn


def clocks(rows, signals, fits, signature, policy):
    if len(rows) != 252 or len(fits) != 13 or len(signals) != len(rows):
        raise ValueError("交易日或训练批次数错误")
    previous = data.CUTOFF
    for i, (r, s) in enumerate(zip(rows, signals, strict=True)):
        block = i // learn.CLOCK
        start = block * learn.CLOCK
        fit = fits[block]
        asof = data.CUTOFF if start == 0 else str(rows[start-1]["date"])
        if not (s["target_date"] == str(r["date"]) and int(s["session"]) == i + 1
                and int(s["batch"]) == int(fit["batch"]) == block+1
                and fit["first_prediction"] == str(rows[start]["date"])
                and int(fit["first_session"]) == start+1
                and s["china_close_date"] == previous < s["target_date"]
                and s["us_session"] < s["target_date"]
                and fit["fit_asof"] == s["fit_asof"] == s["max_label_date"] == asof
                and fit["last_open_signal"] < fit["last_open_label"] == asof
                and fit["last_price_target"] == asof and fit["estimators"] == policy.model
                and s["policy"] == policy.code and s["frozen_sha256"] == signature):
            raise ValueError(f"考核日期、训练截止或规则发生变化，第 {i+1} 日")
        previous = s["target_date"]


def accounting(rows, signals, target):
    orders = [dict(target_date=s["target_date"], asof_date=s["china_close_date"],
                   strategy_weight=float(w)) for s, w in zip(signals, target, strict=True)]
    costs = []
    for bp in (0., 1., 2., 5., 10., 20.):
        slip = bp / 10000
        replay = backtest.replay(rows, orders, {"kind": "forecast_weight", "name": "locked_walk"},
                                 rebalance_on_weight_change_only=True, slippage_rate=slip)
        backtest.verify_consensus_ledger(rows, orders, replay)
        m, curve, _, _ = account.performance(rows, target, slip=slip)
        if not np.allclose(curve, [q["equity"] for q in replay["curve"][1:]], rtol=1e-10, atol=1e-7):
            raise ValueError("原项目账户与独立收益拆分不一致")
        costs.append(dict(extra_slip_bp=bp, **m))
    return costs


def periods(marks):
    groups = defaultdict(list)
    for r in marks:
        groups[r["date"][:7]].append(r)
    for label, records in groups.items():
        yield dict(month=label, days=len(records), last_day=records[-1]["date"],
                   net_return=math.prod(1+x["daily_return"] for x in records)-1,
                   ending_equity=records[-1]["equity"],
                   drawdown_from_running_peak=max(x["drawdown"] for x in records))


def evaluate(folder, output, rows, signals, fits):
    policy, _, signature = freeze.verify(folder)
    clocks(rows, signals, fits, signature, policy)
    w = np.array([r["target"] for r in signals], bool)
    info, marks, orders, trips = account.ledger(rows, signals, w)
    costs = accounting(rows, signals, w)
    hold, hold_curve, _, _ = account.performance(rows, np.ones(len(rows), bool))
    for record, value in zip(marks, hold_curve, strict=True):
        record["hold_equity"] = float(value)
    scenarios = execution.scenarios(rows, {policy.code: w}, [policy.code])
    for label, values in (("daily", marks), ("orders", orders), ("trades", trips),
                          ("months", list(periods(marks))), ("slippage", costs),
                          ("execution", scenarios)):
        market.write_csv(output / f"{label}.csv", values)
    if policy.model in ("ridge", "trees"):
        estimated = np.array([s[policy.model] for s in signals])
    else:
        estimated = np.array([s["mean"] for s in signals])
    prev_close = data.history()[0][-1]["close"]
    actual = np.array([r["close"] for r in rows])
    prior = np.r_[prev_close, actual[:-1]]
    estimates = dict(mean_absolute_error=float(np.mean(abs(prior*(1+estimated) - actual))),
                     previous_close_error=float(np.mean(abs(prior - actual))),
                     direction_accuracy=float(np.mean(np.sign(estimated) == np.sign(actual-prior))))
    bounds = diagnostics.drawdown_bounds(rows, marks)
    trough = int(np.argmax([m["drawdown"] for m in marks]))
    peak = int(np.argmax([account.CAPITAL] + [m["equity"] for m in marks[:trough+1]]))
    summary = dict(frozen_sha256=signature, policy=policy.code, model=policy.model,
                   sessions=len(rows), fits=len(fits), retrain_after_initial=len(fits)-1,
                   course=info, reached_200=bool(info["net_return"] >= 2.),
                   gap_to_300k=3*account.CAPITAL-info["final_equity"],
                   buy_hold=hold, close_peak=marks[peak-1]["date"] if peak else "start",
                   close_trough=marks[trough]["date"], intraday=bounds, prediction=estimates,
                   concentration=diagnostics.concentration(info, marks, trips),
                   input_files=data.fingerprints(data.EXAM),
                   output_csv={p.name: market.digest(p) for p in sorted(output.glob("*.csv"))})
    market.write_json(output / "summary.json", summary)
    print(f"唯一考核方案 {policy.code} | 收益 {info['net_return']:+.2%} | "
          f"期末资产 {info['final_equity']:,.2f} | 最大收盘回撤 {info['max_drawdown']:.2%}")
    return summary
