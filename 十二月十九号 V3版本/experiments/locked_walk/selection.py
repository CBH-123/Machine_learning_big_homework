"""历史排名。数据截止 2025-10-09，候选定好后不再看随后的账户成绩。"""
from collections import defaultdict
from datetime import date
import math

import numpy as np

from experiments.overnight_reversal import account, market
from experiments.relative_reversal import indicators, screen, snapshot
from settings import MARKET
from . import strategy

REFERENCE = strategy.Policy("mean", .001, "style", 0, False)


def read_forecasts(path, prices):
    rows = market.read_csv(path)
    days = [str(r["date"]) for r in prices]
    if not days or days[-1] != str(MARKET.training_cutoff) or [r["target_date"] for r in rows] != days:
        raise ValueError("历史预测日期与历史分区不匹配")
    dates = {"target_date", "decision_bjt", "china_close_date", "us_session", "fit_asof",
             "max_label_date", "ridge_fit", "tcn_fit", "utility_fit"}
    for r in rows:
        if not (r["max_label_date"] <= r["fit_asof"] <= r["china_close_date"] < r["target_date"]
                and r["us_session"] < r["target_date"]):
            raise ValueError("历史预测时钟无效")
        for k, v in r.items():
            if k in dates:
                continue
            r[k] = float(v) if v else None
            if r[k] is not None and not math.isfinite(r[k]):
                raise ValueError("预测值无效")
            if r[k] is None and r["target_date"] >= str(MARKET.validation_start):
                raise ValueError(f"验证信号缺失 {k}")
    return rows


def screen_history(prices, forecasts, quotes):
    """在各验证段开始时才允许参考此前的增量。考核前最后排一次，考核内不变。"""
    if (not prices or any(q["date"] > MARKET.training_cutoff for q in prices)
            or any(q["date"] >= str(MARKET.training_cutoff) for q in quotes)):
        raise ValueError("海外筛选只允许使用历史分区")
    days = [str(q["date"]) for q in prices]
    sessions, fields = indicators.foreign(days, snapshot.LISTED, quotes)
    if list(sessions) != [s["us_session"] for s in forecasts]:
        raise ValueError("美股行情日历不一致")
    ref = np.array([REFERENCE.decision(row)["target"] for row in forecasts], bool)
    cuts = [next(i for i, day in enumerate(days) if day.startswith(str(y))) for y in strategy.YEARS]
    rankings, selections = [], []
    for start, stop in zip(cuts+[len(days)], cuts[1:]+[len(days), len(days)], strict=True):
        first = prices[start]["date"] if start < len(days) else MARKET.start
        args = screen.contributions(prices[:start], ref[:start], {k: f[:start] for k, f in fields.items()}, first)
        ranked = screen.rank(*args)
        picks = screen.choose(ranked, count=strategy.RISK_ASSETS)
        selections.append(picks)
        for j, p in enumerate(ranked, 1):
            rankings.append(dict(first_target=str(first), last_input=days[start-1], rank=j,
                                 selected=int(p in picks), **p))
        if start < stop:
            scores = screen.peak(fields, picks, slice(start, stop))
            for row, score in zip(forecasts[start:stop], scores, strict=True):
                row["shock"] = float(score)
    return rankings, selections[-1]


def assess(prices, forecasts):
    if (not prices or len(prices) != len(forecasts)
            or prices[0]["date"] < MARKET.validation_start
            or any(p["date"] > MARKET.training_cutoff or str(p["date"]) != f["target_date"]
                   for p, f in zip(prices, forecasts, strict=True))):
        raise ValueError("验证只允许使用指定的考核前日期")
    spans = {}
    for y in strategy.YEARS:
        where = [i for i, r in enumerate(prices) if r["date"].year == y]
        spans[y] = slice(where[0], where[-1]+1)
    evaluation = {}
    for policy in strategy.candidates():
        positions = np.array([policy.decision(r)["target"] for r in forecasts], bool)
        stats = {year: account.performance(prices[span], positions[span], slip=strategy.STRESS)[0]
                 for year, span in spans.items()}
        baseline = account.performance(prices, positions)[0]
        evaluation[policy] = (stats, baseline)
    return evaluation


def rank(evaluation, years):
    """候选在其他入场门槛的得分也进入最终排序，避免仅挑一个偶然优秀的阈值。"""
    own, families = {}, defaultdict(list)
    for policy, (stats, _) in evaluation.items():
        own[policy] = strategy.objective([stats[yr] for yr in years])
        families[policy.family].append(own[policy])
    rows = []
    for policy, (stats, plain) in evaluation.items():
        group = families[policy.family]
        score = .5 * own[policy] + .5 * sum(group)/len(group)
        item = dict(code=policy.code, score=score, raw_score=own[policy],
                    worst_drawdown=max(stats[yr]["max_drawdown"] for yr in years),
                    trips=sum(stats[yr]["roundtrips"] for yr in years),
                    **strategy.asdict(policy))
        for year in years:
            item[f"stress_return_{year}"] = stats[year]["net_return"]
            item[f"stress_drawdown_{year}"] = stats[year]["max_drawdown"]
        if len(years) == len(strategy.YEARS):
            item.update(validation_return=plain["net_return"],
                        validation_max_drawdown=plain["max_drawdown"])
        rows.append(item)
    rows.sort(key=lambda r: (-r["score"], r["worst_drawdown"], r["trips"], r["code"]))
    return [dict(validation_rank=j, **r) for j, r in enumerate(rows, 1)]


def select(folder, history):
    prices, _, _, world = history
    if prices[-1]["date"] != MARKET.training_cutoff:
        raise ValueError("历史日期不正确")
    prices = [p for p in prices if p["date"] >= date(2018, 1, 1)]
    forecasts = read_forecasts(folder/"history_forecasts.csv", prices)
    screens, picks = screen_history(prices, forecasts, world)
    i = next(j for j, d in enumerate(prices) if d["date"] >= MARKET.validation_start)
    panel = assess(prices[i:], forecasts[i:])
    table = rank(panel, strategy.YEARS)
    winner = next(p for p in panel if p.code == table[0]["code"])
    sensitivity = []
    for removed in strategy.YEARS:
        years = [year for year in strategy.YEARS if year != removed]
        alternative = rank(panel, years)
        sensitivity.append(dict(omitted_year=removed, alternative=alternative[0]["code"],
                                winner_rank=next(a["validation_rank"] for a in alternative
                                                 if a["code"] == winner.code)))
    orders = [dict(**r, **winner.decision(r)) for r in forecasts[i:]]
    market.write_csv(folder / "validation_signals.csv", orders)
    market.write_csv(folder / "validation_ranking.csv", table)
    market.write_csv(folder / "screen_history.csv", screens)
    market.write_csv(folder / "omit_period.csv", sensitivity)
    return winner, table[0], picks if winner.filter_world else []
