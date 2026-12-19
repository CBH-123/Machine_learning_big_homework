"""本模块只读取历史分区，重新滚动训练，不会打开旧回测或旧预测归档。"""
from collections import deque

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.overnight_reversal import market
from settings import MARKET
from . import data, inputs, learn


def normalize(trace, previous):
    for name in ("spread", "etf"):
        obs = previous[name]
        y = trace[name]
        trace[name + "_z"] = None
        if y is not None:
            if len(obs) == 126:
                trace[name + "_z"] = float((y - np.mean(obs)) / max(np.std(obs), 1e-9))
            obs.append(y)
    return trace


def memory():
    return {k: deque(maxlen=126) for k in ("spread", "etf")}


def train_history(folder, count=4, history=data.HISTORY):
    prices, local, us, _ = data.history(history)
    if prices[-1]["date"] != MARKET.training_cutoff:
        raise ValueError("只允许考核前数据")
    records = inputs.historical(prices, local, us)
    early = next(i for i, r in enumerate(prices) if r["date"].year == 2018)
    valid = next(i for i, r in enumerate(prices) if r["date"] >= MARKET.validation_start)
    output, fits = [], []
    recent = memory()
    with threadpool_limits(1), learn.workers(count) as pool:
        for label, start, stop in (("warm", early, valid), ("validation", valid, len(prices))):
            for i in range(start, stop):
                if (i-start) % learn.CLOCK == 0:
                    model = learn.fit(prices[:i], records[:i], pool)
                    fits.append(dict(block=label, target_date=records[i]["day"], **model.trace))
                    if len(fits) % 5 == 1:
                        print(f"历史拟合 {len(fits)} | {records[i]['day']} | 截止 {model.asof}", flush=True)
                pred = model.predict(records[i], records[i-learn.TCN.lookback+1:i])
                output.append(normalize(pred, recent))
    market.write_csv(folder / "history_forecasts.csv", output)
    market.write_csv(folder / "history_fits.csv", fits)
    print(f"历史期 {len(output)} 天，{len(fits)} 次拟合", flush=True)
    return output, fits
