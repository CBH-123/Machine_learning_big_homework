"""特征只取前一国内交易日及以前的数据，以及已收盘的海外交易日。"""
import numpy as np

import features
from experiments.overnight_reversal import market, signals
from experiments.relative_reversal import indicators, snapshot


def _local(days, quotes):
    if [r["date"] for r in quotes] != days[:-1]:
        raise ValueError("境内辅助数据应严格截止到上一个交易日")
    values = {}
    for symbol in snapshot.LOCAL:
        values[symbol] = {}
        for k in snapshot.fields(symbol):
            series = np.full(len(days), np.nan)
            for j, q in enumerate(quotes):
                value = q[f"{symbol}_{k}"]
                if not value and (symbol, q["date"]) in snapshot.MISSING:
                    continue
                series[j] = float(value)
                if not 0 < series[j] < np.inf:
                    raise ValueError(f"境内行情无效 {symbol}")
            values[symbol][k] = series
    return values


def _value(v):
    return float(v) if np.isfinite(v) else None


def make(rows, local, us):
    """日期序列最后一个交易日的境内价格从未进入该日特征。"""
    days = [str(r["date"]) for r in rows]
    if us[-1]["date"] >= days[-1]:
        raise ValueError("美股日期越界")
    news = market.align(days, us)
    x = signals.lag(features.build_features(rows))
    gate = signals.design(rows, news)
    change, vol = signals.cycle(news)
    broad = np.mean([news.returns[k] for k in signals.BASKETS["big3"]], axis=0)
    start = next(i for i, d in enumerate(days) if d >= "2018")
    local_x = indicators.local(rows[start:], _local(days[start:], local))
    blank = np.zeros(16)
    result = []
    for i, day in enumerate(days):
        j = i - start
        if j >= 0 and (not news.session[i] or news.session[i] >= day):
            raise ValueError("海外收盘时点不正确")
        result.append(dict(
            day=day, asof=days[i-1] if i else "", us_session=str(news.session[i]),
            x=x[i], gate=gate[i], index=float(broad[i]),
            sector=_value(change[i] / vol[i]) if vol[i] > 0 else None,
            spread=local_x.spread[j] if j >= 0 else blank,
            etf=local_x.etf[j] if j >= 0 else blank,
            style=_value(local_x.style[j]) if j >= 0 else None,
            rank=_value(local_x.rank[j]) if j >= 0 else None,
            volume63=_value(local_x.volume_windows[63][j]) if j >= 0 else None,
            volume126=_value(local_x.volume_windows[126][j]) if j >= 0 else None,
            ready=j >= 150,
        ))
    return result


def historical(prices, local, us):
    if len(prices) != len({r["date"] for r in prices}) or str(prices[-1]["date"]) != local[-1]["date"]:
        raise ValueError("训练日线有重复或错位")
    return make(prices, local[:-1], us)


def next_input(prices, local, us, target):
    """只给下一天的日期，不提供当天的价格。末行占位数据会被所有境内特征错开。"""
    if prices[-1]["date"] >= target or local[-1]["date"] != str(prices[-1]["date"]):
        raise ValueError("预测端收到了当日行情或缺少历史")
    # 200 天已覆盖最长 126 天统计窗口、20 天基准及滞后。
    rows = prices[-200:] + [{**prices[-1], "date": target}]
    if us[-1]["date"] >= str(target) or us[-300]["date"] >= str(rows[0]["date"]):
        raise ValueError("美股样本范围错误")
    return make(rows, local[-200:], us[-300:])[-1]


def shock(world, prices, target, picks):
    """只计算已在历史环节锁定的海外风险指标。"""
    if world[-1]["date"] >= str(target):
        raise ValueError("出现尚未收盘的海外行情")
    if not picks:
        return 0.
    days = [str(q["date"]) for q in prices[-150:]] + [str(target)]
    sessions, fields = indicators.foreign(days, [p["asset"] for p in picks], world[-300:])
    if sessions[-1] != world[-1]["date"]:
        raise ValueError("境外日期不匹配")
    vals = [p["direction"] * fields[p["feature"]][-1] for p in picks]
    if not np.isfinite(vals).all():
        raise ValueError("海外风险指标缺失")
    return float(max(vals))
