"""共享熊市过滤：仅依赖信号收盘日已经公布的价格。"""
import statistics

from settings import BEAR, BearConfig


def bear_filter(rows, orders, config: BearConfig = BEAR):
    close = [bar["close"] for bar in rows]
    positions = {str(bar["date"]): i for i, bar in enumerate(rows)}
    day_returns = [0.0] + [b/a-1 for a, b in zip(close, close[1:])]
    signals = []
    required = max(config.momentum_window, config.trend_window-1, config.volatility_window)
    for order in orders:
        i = positions[order["asof_date"]]
        if not order["asof_date"] < order["target_date"]:
            raise ValueError("熊市过滤只能使用成交日前的收盘信息")
        active = False
        if order["switched"] and not order["guard_active"] and i >= required:
            active = (close[i] < (1-config.decline)*close[i-config.momentum_window]
                      and close[i] <= statistics.fmean(close[i-config.trend_window+1:i+1])
                      and statistics.stdev(day_returns[i-config.volatility_window+1:i+1])
                      * config.sessions_per_year**.5 > config.annual_volatility)
        signals.append({**order, "strategy_weight": 0.0 if active else order["strategy_weight"],
                        "bear_filter_active": active})
    return signals
