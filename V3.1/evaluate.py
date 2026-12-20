"""仅在整段指令已生成后评价。计价、清算和误差均不进入预测。"""
from itertools import groupby
import math
import json
import numpy as np

from walk import ARMS, save

CAPITAL, FEE = 100_000., .0005


def account(bars, targets, slip=0.):
    """开盘按净资产比例交易。仅换档时调仓，半仓期间允许权重漂移。"""
    if not bars or len(bars) != len(targets) or not 0 <= slip < 1:
        raise ValueError("账户参数无效")
    cash = equity = peak = CAPITAL
    units = previous = fees = 0.
    orders, curve = [], []
    last = ""

    for i, (b, target) in enumerate(zip(bars, targets, strict=True)):
        day, op, cl = b["date"], b["open"], b["close"]
        if not (day > last and 0 < op < math.inf and 0 < cl < math.inf and target in (0., .5, 1.)):
            raise ValueError("交易日、价格或目标档位无效")
        last = day
        final = i == len(bars)-1
        available = units
        start = cash + units*op
        cost = 0.

        def fill(q, quote, clock):
            nonlocal units, cash, available, fees, cost
            buy = q > 0
            price = quote*(1+slip if buy else 1-slip)
            fee = abs(q)*price*FEE
            if buy and final:
                raise ValueError("末日禁止加仓")
            if not buy:
                if -q > available+1e-8:
                    raise ValueError("违反 T+1")
                available += q
            units += q
            cash -= q*price+fee
            if min(cash, units) < -1e-7:
                raise ValueError("出现透支或空头")
            cash, units = max(cash, 0.), max(units, 0.)
            cost += abs(q)*abs(price-quote)+fee
            fees += fee
            orders.append(dict(date=day, time=clock, side="BUY" if buy else "SELL",
                               quantity=abs(q), price=price, fee=fee, cash=cash, units=units))

        if target != previous:
            gap = target*start-units*op
            # 令交易后的市值比例等于目标值，分母包含实际费用和滑点。
            if gap > 1e-8 and not final:
                q = gap/(op*(1+target*((1+slip)*(1+FEE)-1)))
                fill(q, op, "09:30")
            elif gap < -1e-8:
                q = gap/(op*(1-target*(1-(1-slip)*(1-FEE))))
                fill(-available if target == 0 else max(q, -available), op, "09:30")
        opened = units
        weight = units*op/(cash+units*op)
        if target != previous and not final and abs(weight-target) > 1e-9:
            raise ValueError("调仓后未达到目标档位")
        if final and units > 0:
            fill(-units, cl, "15:00")
        value = cash + units*cl
        # 独立按隔夜和日内盈亏核对现金账。不以次日开盘价结算最后一天。
        if abs(value-(start+opened*(cl-op)-cost)) > 1e-6:
            raise ValueError("账户无法对平")
        peak = max(peak, value)
        curve.append(dict(date=day, target=target, weight=weight, cash=cash, units=units,
                          equity=value, daily_return=value/equity-1, drawdown=1-value/peak))
        previous, equity = target, value

    exposed = [r["weight"] > 1e-8 for r in curve]
    flat = max((sum(1 for _ in g) for active, g in groupby(exposed) if not active), default=0)
    metrics = dict(days=len(curve), final_equity=equity, net_return=equity/CAPITAL-1,
                   max_drawdown=max(r["drawdown"] for r in curve), order_count=len(orders),
                   fees=fees, held_days=sum(exposed), longest_flat=flat,
                   half_targets=targets.count(.5), avg_open_weight=sum(r["weight"] for r in curve)/len(curve))
    return metrics, curve, orders


def interval(values):
    """与 V3 相同的 20 日循环区块抽样，描述该区间的不确定性。"""
    n = len(values)
    rng = np.random.default_rng(20261219)
    starts = rng.integers(n, size=(10000, math.ceil(n/20)))
    idx = ((starts[:, :, None]+np.arange(20)) % n).reshape(len(starts), -1)[:, :n]
    return np.quantile(np.asarray(values)[idx].mean(axis=1), [.025, .975]).tolist()


def quality(base, actual, predicted_return):
    change = actual / base - 1
    forecast = base * (1 + predicted_return)
    delta = np.abs(forecast-actual) - np.abs(base-actual)
    hits = np.sign(predicted_return) == np.sign(change)
    return dict(n=len(actual), hits=int(hits.sum()), accuracy=float(hits.mean()),
                accuracy_ci95=interval(hits), mae=float(np.mean(abs(forecast-actual))),
                naive_mae=float(np.mean(abs(base-actual))), mae_difference_ci95=interval(delta),
                rmse=float(np.sqrt(np.mean((forecast-actual)**2))),
                naive_rmse=float(np.sqrt(np.mean((base-actual)**2))),
                return_mae_bp=float(10000*np.abs(change-predicted_return).mean()),
                zero_mae_bp=float(10000*np.abs(change).mean()))


def evaluate(dest, signals, bars):
    if len(bars) < 2 or any(s["date"] != b["date"] for s, b in zip(signals, bars, strict=True)):
        raise ValueError("行情与信号不匹配")
    p = np.array([r["prev_close"] for r in signals])
    op, cl = (np.array([b[k] for b in bars]) for k in ("open", "close"))
    close_r, open_r = (np.array([s[k] for s in signals]) for k in ("close_ret", "open_ret"))
    if not np.array_equal(p[1:], cl[:-1]):
        raise ValueError("前收错位")
    # 两段各自截断，段末没有同段下一开盘。用昨日收盘模型作同目标代理对照。
    result = dict(first=bars[0]["date"], last=bars[-1]["date"], capital=CAPITAL, fee_per_side=FEE,
                  prediction=dict(close=quality(p, cl, close_r),
                                  next_open=quality(op[:-1], op[1:], open_r[:-1]),
                                  close_proxy_for_next_open=quality(op[:-1], op[1:], close_r[:-1])),
                  strategies={})
    evaluation = []
    for i, b in enumerate(bars):
        has_next = i < len(bars)-1
        evaluation.append(dict(**b, predicted_close=p[i]*(1+close_r[i]),
                               predicted_next_open_after_open=op[i]*(1+open_r[i]),
                               next_date=bars[i+1]["date"] if has_next else "",
                               next_open=op[i+1] if has_next else "",
                               actual_open_ret=op[i+1]/op[i]-1 if has_next else ""))
    save(dest/"evaluation.csv", evaluation)
    daily = [dict(date=b["date"]) for b in bars]
    orders, by_year = [], []
    for name in (*ARMS, "hold"):
        targets = [1. if name == "hold" else s[name+"_target"] for s in signals]
        m, marks, fills = account(bars, targets)
        m["changed_targets_vs_close"] = sum(w != r["close_target"] for w, r in zip(targets, signals))
        for bp in (5, 10):
            stress = account(bars, targets, bp/10000)[0]
            m[f"slip_{bp}bp"] = {k: stress[k] for k in ("net_return", "max_drawdown")}
        result["strategies"][name] = m
        for item, mark in zip(daily, marks, strict=True):
            item.update({f"{name}_{k}": v for k, v in mark.items() if k != "date"})
        orders.extend(dict(strategy=name, **q) for q in fills)
        for year, group in groupby(range(len(bars)), key=lambda i: bars[i]["date"][:4]):
            indices = list(group)
            period = slice(indices[0], indices[-1]+1)
            # 分段从现金起步，末日清算。预测仍沿用连续滚动时钟。
            stats = account(bars[period], targets[period])[0]
            by_year.append(dict(strategy=name, year=year, **stats))
    save(dest/"daily.csv", daily)
    save(dest/"orders.csv", orders)
    save(dest/"annual_reset.csv", by_year)
    (dest/"summary.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n",
                                     encoding="utf8", newline="\n")
    return result

