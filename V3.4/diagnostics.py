"""历史表现的事后诊断。本模块不向交易策略提供任何输入。"""
import csv
from itertools import groupby
import json
import math

import numpy as np

from evaluate import account, paired, quality, summarize
from policy import BASE, PREVIOUS, CURRENT, candidate, exit_day, original
from walk import checked, save
from world import log_returns


def dump(path, record):
    with path.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(record, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")


def development(folder, rows, bars):
    """开发阶段的主要对照与参数敏感性，不能对 2025 年调用。"""
    if rows[-1]["date"] > "2024-12-31":
        raise ValueError("禁止在复核期比较多套参数")
    table = []
    for year, ix in groupby(range(len(rows)), key=lambda j:rows[j]["date"][:4]):
        ids = list(ix)
        batch = [rows[i] for i in ids]
        prices = [bars[i] for i in ids]
        base = [original(r) for r in batch]
        options = {"v3":base}
        for r in batch:
            allowed = not r["local_stop"] and not r["world_stop"] and not r["reasons"]
            support = allowed and r["blend_open"] > 0
            f = r["foreign_open"]
            warm = bool(r["was_v3_long"])
            down = r["index"] < 0
            # 将此前探索过的开仓、延持和减仓假设保留在同一张表里。
            cases = {
                "open_flat_5": .5 * (support and f > .0005),
                "open_flat_10": .5 * (support and f > .001),
                "open_flat_15": .5 * (support and f > .0015),
                "open_flat_20": .5 * (support and f > .002),
                "open_down": .5 * (support and f > 0 and down),
                "hold_0_enter_10": .5 * (support and f > (0 if warm else .001)),
                "hold_5_enter_10": .5 * (support and f > (.0005 if warm else .001)),
                "carry_down_half": .5 * candidate(r),
                "carry_down_0": float(candidate(r,0.)),
                "carry_down_5": float(candidate(r)),
                "carry_down_10": float(candidate(r,.001)),
                "carry_no_down": float(exit_day(r) and f > .0005 and r["blend_open"]>0),
                "carry_no_foreign": float(exit_day(r) and down and r["blend_open"]>0),
                "carry_no_blend": float(exit_day(r) and down and f>.0005),
                "carry_no_model": float(exit_day(r) and down),
                "carry_unfiltered": float(exit_day(r)),
            }
            for k, change in cases.items():
                options.setdefault(k,[]).append(original(r) + change)
        for label, weights in options.items():
            stats = [account(prices, weights, slip=s)[0] for s in (0.,.0005,.001)]
            table.append(dict(year=year, rule=label, changed=sum(a!=b for a,b in zip(base,weights)),
                              net=stats[0]["net_return"], dd=stats[0]["max_drawdown"],
                              orders=stats[0]["order_count"], stress=stats[1]["net_return"],
                              high_slip=stats[2]["net_return"]))
    save(folder/"development.csv",table)


def placebo(rows, bars, draws=10000):
    """每年在原版可延持的交易日里等概率抽取相同次数，完整重算交易成本。"""
    rng = np.random.default_rng(34001)
    years = np.array([x["date"][:4] for x in rows])
    eligible = np.array([exit_day(r) for r in rows])
    base = np.asarray([r["v3_target"] for r in rows], bool)
    true = np.asarray([r["v34_target"] for r in rows], bool)
    change = true != base
    if np.any(change & ~eligible):
        raise ValueError("出现延持以外的改动")
    op, cl = (np.asarray([p[k] for p in bars]) for k in ("open","close"))
    indices = []
    for year in np.unique(years):
        pool = np.where(eligible & (years==year))[0]
        k = int(change[years==year].sum())
        indices.append((pool,k))
    observed = float(log_returns(op,cl,true).sum())
    reference = float(log_returns(op,cl,base).sum())
    for positions, value in ((base,reference),(true,observed)):
        actual = account(bars,positions.astype(float).tolist())[0]["net_return"]
        if abs(actual-math.expm1(value)) > 1e-9:
            raise ValueError("二元仓位对账失败")
    outcomes = []
    for i in range(0,draws,250):
        n = min(250,draws-i)
        target = np.broadcast_to(base,(n,len(base))).copy()
        for pool,k in indices:
            if not k:
                continue
            slots = np.argsort(rng.random((n,len(pool))),axis=1)[:,:k]
            target[np.arange(n)[:,None],pool[slots]] = True
        outcomes.extend(log_returns(op,cl,target.T).sum(axis=0))
    dist = np.array(outcomes)
    return dict(draws=draws, eligible=int(eligible.sum()), extended=int(change.sum()),
                baseline=math.expm1(reference), actual=math.expm1(observed),
                random_net_quantiles_025_50_975=np.expm1(np.quantile(dist,[.025,.5,.975])).tolist(),
                fraction_at_least_actual=float(np.mean(dist >= observed-1e-10)))


def transfer(rows, parts):
    """锁定同一天的仓位，改用其他境内指数/ETF 计价。只作收益敏感性诊断。"""
    data = {}
    for part in parts:
        with checked(part)["china"].open(encoding="utf-8-sig") as handle:
            for item in csv.DictReader(handle):
                data[item["date"]] = item
    output = []
    for symbol in ("sz159915","sz399001","sh000852","sh000905","sh000300","sh000016","sh000001"):
        prices = [dict(date=r["date"], **{k:float(data[r["date"]][symbol+"_"+k])
                                              for k in ("open","close")}) for r in rows]
        m = [account(prices,[x[k+"_target"] for x in rows])[0] for k in (BASE,CURRENT)]
        output.append(dict(asset=symbol, v3=m[0]["net_return"], v34=m[1]["net_return"],
                           gain=m[1]["net_return"]-m[0]["net_return"],
                           v3_dd=m[0]["max_drawdown"], v34_dd=m[1]["max_drawdown"]))
    return output


def describe(folder, label, rows, bars, parts):
    root = folder/label
    stats, daily = summarize(root,label,rows,bars,(BASE,PREVIOUS,CURRENT))
    selected = {s["strategy"]:s for s in stats if s["period"]==label}
    print(label, len(rows), "天",flush=True)
    for k,s in selected.items():
        print(f"{k:5} 净收益 {s['net']:.2%} 回撤 {s['dd']:.2%} 额外单边 5/10 bp "
              f"{s['stress_net']:.2%} / {s['high_slip_net']:.2%} 成交 {s['orders']}", flush=True)
    proof = paired(daily,BASE,CURRENT)
    dump(root/"paired.json",proof)
    dump(root/"placebo.json",placebo(rows,bars))
    save(root/"transfer.csv",transfer(rows,parts))
    prices = np.array([p["open"] for p in bars])
    foreign = np.array([r["foreign_open"] for r in rows[:-1]])
    dump(root/"foreign.json",quality(prices[:-1],prices[1:],foreign))
    changes = []
    for i,(r,item) in enumerate(zip(rows,daily,strict=True)):
        if item["v3_target"] == item["v34_target"]:
            continue
        outcome = prices[i+1]/prices[i]-1 if i+1 < len(bars) else ""
        changes.append(dict(date=r["date"], prior=r["last_cn"], us_session=r["us_session"],
                            index=r["index"], foreign_open=r["foreign_open"],
                            blend_open=r["blend_open"], v3=item["v3_target"], v34=item["v34_target"],
                            next_open_return=outcome))
    if changes:
        save(root/"changes.csv",changes)
    return selected, proof

