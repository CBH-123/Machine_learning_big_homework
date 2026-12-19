"""每次 refit 仅接收已揭晓的交易日。所有模型共用一个时钟。"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
from scipy.special import expit
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
import torch

import features
import tcn
import utility
from settings import MARKET, TCN

SEEDS = tuple(range(1, 11))
CLOCK = MARKET.refit_every
WINDOW = MARKET.train_window
U = [features.FEATURE_NAMES.index(k) for k in utility.FEATURES]
CPU = torch.device("cpu")
MODELS = ("mean", "vote5", "vote6", "ridge", "trees")


def setup():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def workers(count):
    if count < 1:
        raise ValueError("并行进程数必须为正数")
    setup()
    return ProcessPoolExecutor(max_workers=count, initializer=setup)


def _one(job):
    seed, x, y = job
    old = tcn.SEED
    try:
        tcn.SEED = seed
        windows = np.lib.stride_tricks.sliding_window_view(x, TCN.lookback, axis=0)
        net, mu, scale, _ = tcn.fit_window(windows, y, CPU, TCN.epochs)
        return {k: v.detach().numpy() for k, v in net.state_dict().items()}, mu, scale
    finally:
        tcn.SEED = old


def fit_tcn(pool, x, y):
    jobs = [(seed, x, y) for seed in SEEDS]
    result = []
    for weights, mu, scale in pool.map(_one, jobs):
        net = tcn.TinyTCN()
        net.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
        result.append((net.eval(), mu, scale))
    return result


def _scale(x, mu, std):
    return np.clip((x - mu) / std, -4., 4.)


@dataclass
class Fit:
    asof: str
    trace: dict
    net: list
    price: dict
    utility_fit: tuple
    gate: tuple
    flow: dict

    def predict(self, current, previous):
        trace = self.trace
        day = current["day"]
        if not self.asof < day or current["asof"] < self.asof:
            raise ValueError("使用了未到期数据")
        row = dict(target_date=day, decision_bjt=day+" 09:00",
                   china_close_date=current["asof"], us_session=current["us_session"],
                   fit_asof=self.asof, max_label_date=trace["max_label_date"],
                   ridge_fit=self.asof, utility_fit=self.asof,
                   tcn_fit=self.asof if self.net else "")
        x = current["x"]
        if self.net:
            window = np.vstack([*[r["x"] for r in previous[-TCN.lookback+1:]], x]).T[None]
            values = [tcn.predict(net, window, mu, std, CPU) for net, mu, std in self.net]
            row.update({f"seed_{s}": value for s, value in zip(SEEDS, values, strict=True)})
            row["mean"] = float(np.mean(values))
        for name, (model, mu, std) in self.price.items():
            row[name] = float(model.predict(_scale(x[None], mu, std))[0])
        mu, std, coef = self.utility_fit
        row["utility"] = float(expit(coef[0] + np.clip((x[U]-mu)/std, -5, 5) @ coef[1:]))
        gate, mu, std = self.gate
        row["gate"] = float(gate.predict(_scale(current["gate"][None], mu, std)).mean())
        for name in ("spread", "etf"):
            row[name] = (float(self.flow[name].predict(current[name][None]).mean())
                         if name in self.flow else None)
        for key in ("index", "sector", "style", "rank", "volume63", "volume126"):
            row[key] = current[key]
        if any(not np.isfinite(v) for v in row.values() if isinstance(v, float)):
            raise ValueError(f"模型输出无效 {day}")
        return row


def fit(prices, past, pool, *, models=MODELS, paths=("spread", "etf")):
    """t 为即将预测的日期下标。past[r] 中的 x 只使用 r-1 或更早的中国行情。"""
    t = len(prices)
    if t != len(past) or t < WINDOW + TCN.lookback + 60 or str(prices[-1]["date"]) != past[-1]["day"]:
        raise ValueError("未对齐的历史前缀")
    n = WINDOW
    asof = str(prices[-1]["date"])
    close = np.array([q["close"] for q in prices[-n-1:]])
    opening = np.array([q["open"] for q in prices[-n-1:]])
    x = np.array([q["x"] for q in past[-n-TCN.lookback+1:]])
    if not np.isfinite(x).all():
        raise ValueError("训练价格特征不完整")
    # 最新收盘收益为昨日收盘相对前日收盘。仅使用昨日及以前的答案。
    y = close[1:] / close[:-1] - 1
    net = fit_tcn(pool, x, y) if set(models).intersection(MODELS[:3]) else []
    price = {}
    mu, std = x[-n:].mean(axis=0), np.maximum(x[-n:].std(axis=0), 1e-6)
    for name in ("ridge", "trees"):
        if name in models:
            m = (Ridge(alpha=float(n)) if name == "ridge" else
                 ExtraTreesRegressor(n_estimators=100, min_samples_leaf=40, max_depth=5,
                                     max_features=.5, random_state=1, n_jobs=1))
            m.fit(_scale(x[-n:], mu, std), np.clip(y, -.05, .05))
            price[name] = (m, mu, std)
    # 开盘到开盘模型以 t-2 的开盘信号为最后训练样本，标签结束于 t-1。
    util = utility._fit(x[-n-1:-1, U], opening[1:] / opening[:-1] - 1.)
    raw = np.diff(np.log(opening))
    gate_x = np.array([q["gate"] for q in past[-n-1:-1]])
    valid = np.isfinite(gate_x).all(axis=1)
    if valid.sum() < 200 or not valid[-1]:
        raise ValueError("风险门槛模型缺少训练样本")
    gx = gate_x[valid]
    gm, gs = gx.mean(axis=0), np.maximum(gx.std(axis=0), 1e-6)
    gy = np.column_stack((np.clip(raw, -.05, .05), .016*np.sign(raw)))[valid]
    gate = Ridge(alpha=float(len(gx))).fit(_scale(gx, gm, gs), gy)
    flows = {}
    nf = 0
    if paths and asof >= "2019-12-31":
        # 每个样本的波动率只用该样本开盘前已经揭晓的 20 个开盘收益。
        earlier = np.array([p["open"] for p in prices[-n-22:]])
        spans = np.lib.stride_tricks.sliding_window_view(np.diff(np.log(earlier)), 20)
        sigma = np.maximum(spans[:n].std(axis=1), .01)
        ys = np.column_stack((np.clip(raw/sigma, -2, 2), np.sign(raw)))
        use = np.array([q["ready"] for q in past[-n-1:-1]])
        nf = int(use.sum())
        if nf < 200 or not use[-1]:
            raise ValueError("价差模型训练样本不足")
        for name in paths:
            mat = np.array([q[name] for q in past[-n-1:-1]])[use]
            alpha = {"spread": .25, "etf": 4.}[name] * nf
            flows[name] = Ridge(alpha=alpha).fit(mat, ys[use] - ys[use].mean(axis=0))
    trace = dict(fit_asof=asof, max_label_date=asof,
                 first_price_target=past[-n]["day"], last_price_target=past[-1]["day"],
                 first_open_signal=past[-n-1]["day"], last_open_signal=past[-2]["day"],
                 last_open_label=past[-1]["day"], n_close=n, n_utility=n,
                 n_gate=int(valid.sum()), n_flow=nf, n_tcn=len(net),
                 estimators="|".join(models), flows="|".join(flows))
    return Fit(asof, trace, net, price, util, (gate, gm, gs), flows)
