"""回顾性候选、成本和稳定性检验。这里的比较不反馈到下单函数。"""
from __future__ import annotations

from itertools import product
import math

import numpy as np

from settings import MARKET
from . import account, base, signals


def yearly(rows, log_returns):
    """保留连续持仓和跨年跳空，年末不重置，2025 年历史段为不完整年度。"""
    years = np.asarray([r["date"].year for r in rows])
    for year in np.unique(years):
        ix = np.flatnonzero(years == year)
        values = log_returns[ix]
        equity = np.exp(np.cumsum(values))
        peak = np.maximum.accumulate(np.maximum(1., equity))
        yield {"year": int(year), "first_day": str(rows[ix[0]]["date"]),
               "last_day": str(rows[ix[-1]]["date"]), "days": len(ix),
               "net_return": float(equity[-1] - 1), "max_drawdown": float(max(1 - equity / peak))}


def rank_history(rows, flags, candidates):
    """只接受考核前数据。这个排序只是在已探索的最后一组候选中做对照。"""
    if not rows or any(r["date"] > MARKET.training_cutoff for r in rows):
        raise ValueError("历史评分禁止使用考核期或更晚的数据")
    result = []
    for name in candidates:
        summary, _, daily, _ = account.performance(rows, flags[name])
        annual = [item["net_return"] for item in yearly(rows, daily)]
        normal = math.expm1(sum(daily) * 252 / len(rows))
        # 0.10% 单边不利滑点，买卖各一次，每次完整交易精确扣减。
        cost = math.log1p(-.001) - math.log1p(.001)
        stressed = math.expm1((sum(daily) + summary["roundtrips"] * cost) * 252 / len(rows))
        median, worst = float(np.median(annual)), min(annual)
        score = .5 * (normal + stressed - summary["max_drawdown"]) + .25 * (median + worst)
        result.append({
            "strategy": name, "score": score, "annualized": normal,
            "stressed_annualized": stressed, "median_year": median, "worst_year": worst,
            "max_drawdown": summary["max_drawdown"], "roundtrips": summary["roundtrips"],
            "net_return": summary["net_return"],
        })
    result.sort(key=lambda x: (-x["score"], x["strategy"]))
    return [dict(history_rank=i+1, **r) for i, r in enumerate(result)]


def course_grid(rows, flags, history):
    table = []
    for rank in history:
        name = rank["strategy"]
        summary = account.performance(rows, flags[name])[0]
        table.append(dict(strategy=name, history_rank=rank["history_rank"], **summary))
    return sorted(table, key=lambda x: (-x["net_return"], x["strategy"]))


def seed_checks(rows, records, news, ids, flags, pick):
    """每一列只更换价格模型的随机种子，效用模型、外部行情和决策规则相同。"""
    matrix = signals.core_votes(records, seeds=True)
    triggers = dict(signals.grid(news, ids))
    table = []
    for j, seed in enumerate((*base.SEEDS, "mean_prediction")):
        core = matrix[:, j]
        for name in dict.fromkeys(("dual", pick, signals.TARGET)):
            weight = core if name == "dual" else signals.combine(
                core, triggers[name], flags["sector_only"], flags["allowed"])
            if seed == base.DEFAULT and not np.array_equal(weight, flags[name]):
                raise ValueError("默认种子信号不符")
            m = account.performance(rows, weight)[0]
            stressed = account.performance(rows, weight, slip=.001)[0]["net_return"]
            table.append(dict(strategy=name, seed=seed, return_slip_10bp=stressed, **m))
    return table


def sensitivity(rows, news, ids, flags):
    result = []
    for n, multiple in product((63, 100, 126, 150, 189, 252), (.8, .9, 1., 1.1, 1.25, 1.5)):
        change, vol = signals.cycle(news, window=n)
        industry = change[ids] < -multiple * vol[ids]
        weight = signals.combine(flags["dual"], flags["index_only"], industry, flags["allowed"])
        result.append(dict(window=n, multiple=multiple, **account.performance(rows, weight)[0]))
    return result


def cost_checks(rows, flags, names):
    scenarios = [(0., 0.), (.001, 0.)]
    scenarios += [(account.FEE, bp / 10000) for bp in (0, 1, 2, 3, 5, 10, 15, 20)]
    return [dict(strategy=name, **account.performance(rows, flags[name], fee, slip)[0])
            for name in names for fee, slip in scenarios]


def concentration(summary, marks, trips):
    r = np.log1p([m["daily_return"] for m in marks])
    t = np.log1p([m["net_return"] for m in trips])
    # 仅为事后集中度测量，不形成交易信号。
    return {
        "best_day": marks[int(np.argmax(r))]["date"],
        "best_day_return": math.expm1(max(r)),
        "slippage_bp_to_double": 1e4 * math.tanh(
            (math.log1p(summary["net_return"]) - math.log(2)) / (2 * len(t))),
        "without_top_days": {str(k): math.expm1(sum(np.sort(r)[:-k])) for k in (1, 3, 5, 10)},
        "without_top_trips": {str(k): math.expm1(sum(np.sort(t)[:-k])) for k in (1, 3, 5, 10)},
    }


def rolling_years(rows, flags, names, width=252):
    """每个重叠窗口从现金开始，末日结清。分位数只用于描述样本。"""
    table = []
    for name in names:
        values = []
        for left in range(len(rows) - width + 1):
            window = slice(left, left + width)
            values.append(account.performance(rows[window], flags[name][window])[0]["net_return"])
        q = np.quantile(values, [0, .1, .5, .9, 1])
        table.append({"strategy": name, "days": width, "windows": len(values),
                      "negative": int(np.sum(np.array(values) < 0)),
                      "doubled": int(np.sum(np.array(values) >= 1)),
                      **dict(zip(("min", "p10", "median", "p90", "max"), q, strict=True))})
    return table


def forecasts(rows, ids, records, scores):
    """点位与开盘收益是不同目标。最后一日没有区间内的次日开盘标签。"""
    close = np.array([r["close"] for r in rows])
    opening = np.array([r["open"] for r in rows])[ids]
    price, prev = close[ids], close[ids - 1]
    pred = np.array([[float(v[f"tcn_{s}"]) for s in base.SEEDS] for v in records])
    actual = np.diff(np.log(opening))
    ridge = np.array([s["ridge_return"] for s in scores[:-1]])
    gate = np.array([s["gate_score"] for s in scores[:-1]])

    def evaluate(task, model, y, estimate, origin):
        err = estimate - y
        active = estimate != origin
        direction = (np.sign(estimate[active] - origin[active]) == np.sign(y[active] - origin[active]))
        return dict(task=task, model=model, observations=len(y), mae=float(np.mean(abs(err))),
                    rmse=float(np.sqrt(np.mean(err ** 2))), directional_calls=int(active.sum()),
                    directional_accuracy=float(direction.mean()) if len(direction) else "")

    zero = np.zeros_like(actual)
    return [
        evaluate("close_points", "previous_close", price, prev, prev),
        evaluate("close_points", "tcn", price, prev * (1 + pred[:, base.SEEDS.index(base.DEFAULT)]), prev),
        evaluate("close_points", "mean_prediction", price, prev * (1 + pred.mean(axis=1)), prev),
        evaluate("open_to_open_log", "zero", actual, zero, zero),
        evaluate("open_to_open_log", "ridge", actual, ridge, zero),
        evaluate("open_to_open_log", "gate", actual, gate, zero),
    ]


def gate_effect(rows, scores, flags):
    """逐次恢复被否决的一个目标。对照各自独立计算，收益差不能相加。"""
    chosen = flags[signals.TARGET]
    without_gate = flags["no_gate"]
    items = []
    for i in np.flatnonzero(without_gate & ~chosen):
        alternative = chosen.copy()
        alternative[i] = True
        s, m, *_ = account.performance(rows, alternative)
        items.append(dict(date=scores[i]["target_date"], gate_score=scores[i]["gate_score"],
                          dual=scores[i]["dual"], index_trigger=scores[i]["index_trigger"],
                          cyclical_trigger=scores[i]["cyclical_trigger"],
                          net_return_if_restored=s["net_return"], max_drawdown=s["max_drawdown"],
                          final_equity=float(m[-1]), roundtrips=s["roundtrips"]))
    return items


def drawdown_bounds(rows, marks):
    """持仓日分别假设最低点在最高点前和后，计算两条日内回撤边界。"""
    def worst(order):
        peak = account.CAPITAL
        peak_day = "start"
        largest = {"max_drawdown": 0., "peak": "start", "trough": "start"}
        last_cash, last_units = account.CAPITAL, 0.
        for row, mark in zip(rows, marks, strict=True):
            path = [last_cash + last_units * row["open"]]
            if mark["held_after_open"]:
                # 末日收盘清算时，从昨日记录恢复日内库存。建仓时可能有舍入残余。
                units = mark["units"] or last_units
                cash = mark["cash"] if mark["units"] else last_cash
                path.extend(cash + units * row[k] for k in ("open", *order, "close"))
            path.append(mark["equity"])
            for equity in path:
                if equity > peak:
                    peak, peak_day = equity, mark["date"]
                if 1 - equity / peak > largest["max_drawdown"]:
                    largest = dict(max_drawdown=1 - equity / peak, peak=peak_day, trough=mark["date"])
            last_cash, last_units = mark["cash"], mark["units"]
        return largest

    return {"low_first": worst(("low", "high")), "high_first": worst(("high", "low"))}
