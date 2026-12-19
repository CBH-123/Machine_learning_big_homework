"""前收盘产生两票，次日北京时间 09:00 合并已收盘的美股行情。"""
from __future__ import annotations

from itertools import product

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.linear_model import Ridge

import features
import settings
from .base import SEEDS, buffer
from .market import FIRST_TRAIN

TARGET = "big3_mean_100"
BASKETS = {
    "big3": ("GSPC", "IXIC", "DJI"),
    "spynas": ("SPY", "IXIC"),
    "risk": ("GSPC", "RUT", "DJI", "IXIC", "SOX"),
    "tech": ("IXIC", "SOX", "XLK"),
    "cyc": ("XLF", "XLI", "XLY"),
    "sectors": ("XLF", "XLI", "XLY", "XLK", "XBI", "XLE", "XLP"),
    "usETF": ("SPY", "QQQ", "DIA", "IWM", "SMH"),
}
REDUCE = {"mean": np.mean, "med": np.median, "all": np.max, "any": np.min}
THRESHOLDS_BP = (100, 150, 200)
LOCAL = ("return_1", "return_5", "return_20", "ma_gap_20", "ma_gap_60",
         "volatility_20", "candle_body", "candle_range", "upper_shadow",
         "lower_shadow", "amount_ratio_20", "price_position_20")
GLOBAL = ("SPY", "IXIC", "ASHR", "CNXT", "VIX", "KWEB")
GATE = -.003
CYCLE_WINDOW = 126


def lag(values):
    return np.concatenate((np.full_like(values[:1], np.nan, dtype=float), values[:-1]))


def rolling(x, n, fn=np.mean):
    return np.r_[np.full(n - 1, np.nan), fn(sliding_window_view(x, n), axis=1)]


def design(rows, news):
    """第 i 行只能用 i-1 日及更早的中国行情，和 i 日开盘前的海外数据。"""
    opening = np.array([r["open"] for r in rows], float)
    close = np.array([r["close"] for r in rows], float)
    gap = np.log(opening / lag(close))
    session = np.log(close / opening)
    price = features.build_features(rows)
    local = np.column_stack((
        price[:, [features.FEATURE_NAMES.index(k) for k in LOCAL]],
        gap, rolling(gap, 5), rolling(session, 5), rolling(gap, 20), rolling(session, 20),
    ))
    us = news.returns
    foreign = np.column_stack((
        *(us[s] for s in GLOBAL),
        *(us[s] / (rolling(us[s], 20, np.std) + 1e-6) for s in ("SPY", "IXIC")),
        news.regular["SPY"], news.regular["CNXT"],
        us["CNXT"] - lag(np.log(close / lag(close))), us["IXIC"] - us["SPY"],
    ))
    x = np.column_stack((lag(local), foreign))
    x[np.array([str(r["date"]) < FIRST_TRAIN for r in rows])] = np.nan
    return x


def gate_forecasts(rows, x, targets, refit=settings.MARKET.refit_every):
    """预测第 i 至 i+1 个开盘的对数收益和方向分值，最近成熟标签是 i-2。"""
    opening = np.array([r["open"] for r in rows])
    raw = np.diff(np.log(opening))
    labels = np.column_stack((np.clip(raw, -.05, .05), .016 * np.sign(raw)))
    valid = np.isfinite(x).all(axis=1)
    result = []
    if (not len(targets) or targets[0] < 2 or targets[-1] >= len(rows)
            or np.any(np.diff(targets) != 1) or refit <= 0):
        raise ValueError("待预测日期必须连续，重训间隔为正")
    for offset in range(0, len(targets), refit):
        block = targets[offset:offset+refit]
        i = block[0]
        train = np.flatnonzero(valid[:i-1])[-settings.MARKET.train_window:]
        if len(train) < 200 or train[-1] + 1 >= i or not valid[block].all():
            raise ValueError("训练样本不足、标签未成熟或当天信号缺失")
        mu = x[train].mean(axis=0)
        scale = np.maximum(x[train].std(axis=0), 1e-6)

        def standardize(ids):
            return np.clip((x[ids] - mu) / scale, -4, 4)

        model = Ridge(alpha=float(len(train)))
        model.fit(standardize(train), labels[train])
        for j, (ret, direction) in zip(block, model.predict(standardize(block)), strict=True):
            result.append({
                "ridge_fit": str(rows[i - 1]["date"]),
                "max_label_date": str(rows[train[-1] + 1]["date"]),
                "ridge_n": len(train), "ridge_return": float(ret), "ridge_direction": float(direction),
                "gate_score": float((ret + direction) / 2),
            })
    return result


def core_votes(records, seeds=False):
    utility = np.array([r["utility_score"] for r in records]) > settings.UTILITY.cutoff
    if seeds:
        values = np.array([[float(r[f"tcn_{s}"]) for s in SEEDS] for r in records])
        preds = np.column_stack((values, values.mean(axis=1)))
        return buffer(preds) & utility[:, None]
    return buffer([r["predicted_return"] for r in records]) & utility


def core_by_block(records):
    """分段重置 TCN 缓冲，不为每个评估年份人为重置。"""
    result = np.empty(len(records), bool)
    first = 0
    for i in range(1, len(records) + 1):
        if i == len(records) or records[i]["block"] != records[first]["block"]:
            result[first:i] = core_votes(records[first:i])
            first = i
    return result


def scores(rows, news, records):
    days = np.array([str(r["date"]) for r in rows])
    indices = np.searchsorted(days, [r["target_date"] for r in records])
    if (np.any(indices < 1) or np.any(indices >= len(days)) or np.any(np.diff(indices) != 1)
            or not np.array_equal(days[indices], [r["target_date"] for r in records])
            or not np.array_equal(days[indices - 1], [r["asof_date"] for r in records])):
        raise ValueError("预测与日历未按前一收盘、下一开盘对齐")
    x = design(rows, news)
    # 考核期首日重新拟合，此后每 20 个交易日更新。后续检验保持同一日程。
    split = np.searchsorted(days[indices], str(settings.MARKET.start))
    gate = []
    for block in (indices[:split], indices[split:]):
        if len(block):
            gate.extend(gate_forecasts(rows, x, block))
    return indices, gate


def cycle(news, window=CYCLE_WINDOW):
    change = np.mean([news.regular[k] for k in BASKETS["cyc"]], axis=0)
    past_vol = lag(rolling(change, window, np.std))
    return change, past_vol


def grid(news, indices):
    for name, agg, bp in product(BASKETS, REDUCE, THRESHOLDS_BP):
        r = REDUCE[agg]([news.returns[k][indices] for k in BASKETS[name]], axis=0)
        yield f"{name}_{agg}_{bp}", r < -bp / 10000


def combine(core, trigger, industry, allowed):
    return (core | trigger | industry) & allowed


def prepare(rows, records, news):
    ids, gate = scores(rows, news, records)
    core = core_by_block(records)
    risk = np.array([s["gate_score"] for s in gate])
    if not np.isfinite(risk).all():
        raise ValueError("风险模型输出无效")
    allowed = risk > GATE
    change, vol = cycle(news)
    if not np.isfinite(vol[ids]).all() or np.any(vol[ids] <= 0):
        raise ValueError("周期行业波动率不可用")
    industry = change[ids] < -vol[ids]
    broad = np.mean([news.returns[k][ids] for k in BASKETS["big3"]], axis=0)
    dip = broad < -.01
    flags = {"hold": np.ones(len(ids), bool), "dual": core, "allowed": allowed,
             "dual_gate": core & allowed,
             "index_only": dip, "sector_only": industry, "dual_index": core | dip,
             "dual_sector": core | industry, "no_gate": core | dip | industry,
             "no_dual": (dip | industry) & allowed}
    for name, trigger in grid(news, ids):
        flags[name] = combine(core, trigger, industry, allowed)
    signals = []
    for j, (i, pred, risk_row) in enumerate(zip(ids, records, gate, strict=True)):
        asof, day = pred["asof_date"], pred["target_date"]
        if not (risk_row["max_label_date"] <= risk_row["ridge_fit"] <= asof < day
                and max(pred["tcn_fit"], pred["utility_fit"]) <= asof
                and news.session[i] and news.session[i] < day):
            raise ValueError(f"决策时钟错误：{day}")
        signals.append({
            "target_date": day, "decision_bjt": day + " 09:00", "china_close_date": asof,
            "us_session": str(news.session[i]), "new_us_sessions": int(news.count[i]),
            "tcn_fit": pred["tcn_fit"], "utility_fit": pred["utility_fit"],
            "tcn_return": pred["predicted_return"], "utility_score": pred["utility_score"],
            **risk_row, "index_mean": float(broad[j]), "cyclical_mean": float(change[i]),
            "prior_sigma": float(vol[i]), "dual": int(core[j]), "index_trigger": int(dip[j]),
            "cyclical_trigger": int(industry[j]), "gate_allows": int(allowed[j]),
            "target": int(flags[TARGET][j]),
        })
    return ids, signals, flags
