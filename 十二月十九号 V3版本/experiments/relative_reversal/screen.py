"""筛选海外异常波动。只让评分函数接触该段之前的行情与仓位。"""
from dataclasses import dataclass

import numpy as np

from experiments.overnight_reversal import account
from settings import MARKET
from . import snapshot

LEVELS = np.array([1., 1.25, 1.5, 1.75, 2.])
COUNT = 3


def log_returns(rows, targets):
    """多列并行复算历史净值，最后一天不新买。独立逐笔对账见 audit.py。"""
    pos = np.asarray(targets, bool).copy()
    if len(rows) != len(pos) or not rows:
        raise ValueError("回测天数与仓位数不一致")
    op, cl = (np.array([r[k] for r in rows]) for k in ("open", "close"))
    shape = (-1,) + (1,) * (pos.ndim - 1)
    prev = np.roll(pos, 1, axis=0)
    prev[0] = False
    pos[-1] &= prev[-1]
    buy, sell = pos & ~prev, prev & ~pos
    sell[-1] |= pos[-1]
    return (pos * np.log(cl / op).reshape(shape)
            + prev * np.log(op / np.roll(cl, 1)).reshape(shape)
            - buy * np.log1p(account.FEE) + sell * np.log1p(-account.FEE))


def contributions(rows, reference, features, first_target):
    """对每个标的、每个分量的两个方向，独立计算五档阈值下的逐年增量。"""
    if (not rows or len(rows) != len(reference)
            or any(r["date"] >= first_target or r["date"] > MARKET.training_cutoff for r in rows)
            or any(len(x) != len(rows) for x in features.values())):
        raise ValueError("筛选输入必须严格早于生效日且不晚于考核前截止日")
    years = np.asarray([r["date"].year for r in rows])
    blocks = np.unique(years)
    if len(blocks) < 4:
        raise ValueError("至少需要四个日历年")
    base = log_returns(rows, reference)
    names = [(name, sign) for name in features for sign in (1, -1)]
    results = []
    for i in range(0, len(names), 48):
        cols = np.column_stack([features[n] * sign for n, sign in names[i:i + 48]])
        w = reference[:, None, None] & ~(cols[:, :, None] > LEVELS)
        delta = log_returns(rows, w) - base[:, None, None]
        results.append(np.stack([delta[years == yr].sum(axis=0) for yr in blocks]))
    return names, blocks, np.concatenate(results, axis=1)


def rank(names, years, contributions, omit=None):
    """较弱时期得到额外权重。排名取不同标的，每个最多出现一次。"""
    cut = len(years) * 2 // 3
    keep = np.ones(len(years), bool) if omit is None else years != omit
    early = contributions[:cut][keep[:cut]].mean(axis=0)
    recent = contributions[cut:][keep[cut:]].mean(axis=0)
    measure = .25 * (early + recent) + .5 * np.minimum(early, recent)
    value = measure.mean(axis=1)
    result, seen = [], set()
    for j in np.argsort(-value, kind="stable"):
        feature, sign = names[j]
        asset = feature.split(".")[0]
        if asset in seen:
            continue
        seen.add(asset)
        result.append(dict(asset=asset, feature=feature, direction=sign,
                           pool="index" if asset in snapshot.INDICES else "listed",
                           early_log_delta=float(early[j].mean()),
                           recent_log_delta=float(recent[j].mean()), score=float(value[j])))
    return result


def choose(ranking, count=COUNT, indices=False):
    return [r for r in ranking if indices or r["pool"] == "listed"][:count]


def peak(features, picks, interval):
    return np.fmax.reduce([p["direction"] * features[p["feature"]][interval] for p in picks])


@dataclass
class Filter:
    score: np.ndarray
    inclusive: np.ndarray
    rank_log: list
    stability: list
    course_scores: np.ndarray
    choices: list


def rolling_screen(rows, reference, features):
    """启动四年后按年换指标。考核期首日重新排一次，随后不再重选。"""
    days = np.array([str(r["date"]) for r in rows])
    n = len(days)
    split = int(np.searchsorted(days, str(MARKET.start)))
    if split == 0 or split >= n or days[split] != str(MARKET.start):
        raise ValueError("考核起点不存在")
    cuts = [i for i in range(1, split) if days[i][:4] != days[i-1][:4]
            and int(days[i][:4]) >= int(days[0][:4]) + 4] + [split]
    scores = np.full(n, np.nan)
    inclusive = scores.copy()
    history, stability, choices = [], [], []
    for i, stop in zip(cuts, cuts[1:] + [n], strict=True):
        args = contributions(rows[:i], reference[:i], {k: x[:i] for k, x in features.items()},
                             rows[i]["date"])
        table = rank(*args)
        picks = choose(table)
        if len(picks) != COUNT:
            raise ValueError("可选标的不足")
        for j, r in enumerate(table, 1):
            history.append(dict(first_target=days[i], last_input=days[i-1], overall_rank=j,
                                selected=int(r in picks), **r))
        scores[i:stop] = peak(features, picks, slice(i, stop))
        inclusive[i:stop] = peak(features, choose(table, indices=True), slice(i, stop))
        if i == split:
            choices = choose(table, count=5)
            for year in args[1]:
                # 仅删去该年的增量贡献，未重新训练基础模型。
                for j, row in enumerate(choose(rank(*args, omit=year)), 1):
                    stability.append(dict(omitted_year=int(year), rank=j, **row))
    parts = np.column_stack([p["direction"] * features[p["feature"]][split:] for p in choices])
    return Filter(scores, inclusive, history, stability, parts, choices)
