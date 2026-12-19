"""盘前可知的中外市场特征和 ETF 价差模型。"""
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import Ridge

from experiments.overnight_reversal import market
from experiments.overnight_reversal.signals import lag, rolling
from settings import MARKET
from . import snapshot


def standard(series, window=126):
    """用此前 window 个观测标准化。窗口不完整时不产生交易触发。"""
    x = np.asarray(series, float)
    if x.ndim != 1 or window < 2:
        raise ValueError("标准化需要一列数据和至少两天的窗口")
    if len(x) <= window:
        return np.full_like(x, np.nan)
    mean = lag(rolling(x, window))
    std = lag(rolling(x, window, np.std))
    return (x - mean) / np.maximum(std, 1e-9)


def percentile(x, window=126):
    if len(x) <= window:
        return np.full_like(x, np.nan)
    w = np.lib.stride_tricks.sliding_window_view(x, window + 1)
    rank = ((w[:, :-1] < w[:, -1:]).sum(axis=1) + .5) / (window + 1)
    return np.r_[np.full(window, np.nan), np.where(np.isfinite(w).all(axis=1), rank, np.nan)]


def read_local(days, source=snapshot.DATA):
    # 数据从 2018 年开始，最后一个信号最多使用前一交易日。
    quotes = market.read_csv(source / snapshot.CN)
    quotes = [q for q in quotes if q["date"] < days[-1]]
    if [q["date"] for q in quotes] != list(days[:-1]):
        raise ValueError("境内指数、ETF 与教师行情日历不一致")
    values = {}
    for symbol in snapshot.LOCAL:
        fields = {}
        for k in snapshot.fields(symbol):
            series = np.full(len(days), np.nan)
            for j, q in enumerate(quotes):
                value = q[f"{symbol}_{k}"]
                if not value and (symbol, q["date"]) in snapshot.MISSING:
                    continue
                series[j] = float(value)
                if not 0 < series[j] < np.inf:
                    raise ValueError(f"境内行情数据错误 {symbol}")
            fields[k] = series
        values[symbol] = fields
    return values


def foreign(days, symbols, quotes):
    """中国交易日期 t 对齐严格早于 t 的最近美股交易日。"""
    calendar = np.asarray([q["date"] for q in quotes], dtype="datetime64[D]")
    cn = np.asarray(days, dtype="datetime64[D]")
    idx = np.searchsorted(calendar, cn, side="left") - 1
    if (len(cn) < 1 or np.any(idx < 0) or np.isnat(calendar).any() or np.isnat(cn).any()
            or np.any(np.diff(calendar.astype(int)) <= 0) or np.any(np.diff(cn.astype(int)) <= 0)):
        raise ValueError("境外交易日历缺失或乱序")
    active = np.diff(idx, prepend=idx[0]) > 0
    features = {}
    for sym in symbols:
        op, cl = (np.array([float(q[f"{sym}_{k}"]) for q in quotes]) for k in ("open", "close"))
        if not (np.isfinite([op, cl]).all() and min(op.min(), cl.min()) > 0):
            raise ValueError(f"美股开收盘价无效 {sym}")
        logs = np.log(cl[idx])
        change = np.diff(logs, prepend=logs[0])
        body = np.where(active, np.log(cl[idx] / op[idx]), 0.)
        # gap 为累计涨跌减最后一场日内变动。长假时含更早的美股交易。
        for kind, arr in (("day", change), ("body", body), ("gap", change - body)):
            features[f"{sym}.{kind}"] = standard(np.clip(arr, -.25, .25))
    return calendar[idx].astype(str), features


def _mat(columns):
    x = np.column_stack([standard(v) for v in columns])
    # 初始不足一窗和已知缺失引起的无效特征统一使用标准化后的中性值。
    return np.nan_to_num(np.clip(x, -3., 3.), nan=0.)


@dataclass
class Local:
    style: np.ndarray
    rank: np.ndarray
    volume: np.ndarray
    spread: np.ndarray
    full: np.ndarray
    etf: np.ndarray
    volume_windows: dict


def local(rows, quotes):
    """每个境内特征整体错开一天，同日价格和成交量不可见。"""
    opening, close, volume = (np.asarray([r[k] for r in rows], float)
                              for k in ("open", "close", "volume"))
    body = np.log(close / opening)
    change = np.log(close / lag(close))
    gap = np.log(opening / lag(close))
    vol = np.log(volume / lag(volume))
    blue = ("sh000300", "sh000016", "sh000001")
    contrast = lag(np.mean([np.log(quotes[k]["close"] / quotes[k]["open"]) for k in blue],
                           axis=0) - body)
    thin = lag(np.log(volume / rolling(volume, 3)))
    pairs = []
    for fund, index in snapshot.PAIRS:
        a, b = quotes[fund], quotes[index]
        op = np.log(a["open"] / b["open"])
        cl = np.log(a["close"] / b["close"])
        pairs.extend(lag(x) for x in (cl - lag(cl), cl - op, op - lag(cl), cl - rolling(cl, 20)))
    differences = []
    for sym in snapshot.COMPARE:
        q = quotes[sym]
        op, cl, vo = q["open"], q["close"], q["volume"]
        differences.append([lag(x) for x in (
            np.log(cl / lag(cl)) - change, np.log(cl / op) - body,
            np.log(vo / lag(vo)) - vol, np.log(op / lag(cl)) - gap,
        )])
    context = np.mean(differences, axis=0)
    etf = _mat(pairs)
    others = _mat(context)
    short = etf[:, [i for i in range(etf.shape[1]) if i % 4 != 3]]
    volume_windows = {window: standard(thin, window) for window in (21, 42, 63, 126)}
    return Local(standard(contrast), percentile(contrast), volume_windows[63],
                 np.column_stack((short, others)), np.column_stack((etf, others)), etf, volume_windows)


@dataclass
class Forecast:
    z: np.ndarray
    fit: np.ndarray
    observations: np.ndarray


def predict(rows, x, penalty, refit=MARKET.refit_every):
    """t 日开盘前训练时，最后一个可用的开盘到开盘标签为 t-2 至 t-1。"""
    days = np.asarray([str(r["date"]) for r in rows])
    if (x.ndim != 2 or len(x) != len(days) or not np.isfinite(x).all() or penalty <= 0
            or refit <= 0 or np.any(days[1:] <= days[:-1])):
        raise ValueError("价差模型特征、参数或日期无效")
    prices = np.asarray([r["open"] for r in rows], float)
    ret = np.r_[np.diff(np.log(prices)), np.nan]
    vol = np.maximum(lag(lag(rolling(ret, 20, np.std))), .01)
    labels = np.column_stack((np.clip(ret / vol, -2., 2.), np.sign(ret)))
    result = np.full(len(days), np.nan)
    last_label = np.full(len(days), "", dtype="<U10")
    ntrain = np.zeros(len(days), dtype=int)
    first = int(np.searchsorted(days, "2020-01-01"))
    for pos in range(first, len(days), refit):
        train = np.arange(max(pos - 1 - MARKET.train_window, 130), pos - 1)
        if (len(train) < 200 or train[-1] + 1 >= pos or not np.isfinite(labels[train]).all()):
            raise ValueError("价差模型的训练样本不足或标签未成熟")
        target = labels[train] - labels[train].mean(axis=0)
        model = Ridge(alpha=len(train) * penalty).fit(x[train], target)
        span = slice(pos, pos + refit)
        result[span] = model.predict(x[span]).mean(axis=1)
        last_label[span] = days[train[-1] + 1]
        ntrain[span] = len(train)
    return Forecast(standard(result), last_label, ntrain)
