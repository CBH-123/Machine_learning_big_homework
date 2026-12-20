"""仅在整段指令已生成后评价。计价、清算和误差均不进入预测。"""
from itertools import groupby
import math
import json
import numpy as np

from walk import save

CAPITAL, FEE = 100_000., .0005


def account(bars, targets, slip=0.):
    """开盘按净资产比例交易。仅换档时调仓，同档期间允许权重漂移。"""
    if not bars or len(bars) != len(targets) or not 0 <= slip < 1:
        raise ValueError("账户参数无效")
    cash = equity = peak = CAPITAL
    units = previous = fees = 0.
    orders, curve = [], []
    last = ""

    for i, (b, target) in enumerate(zip(bars, targets, strict=True)):
        day, op, cl = b["date"], b["open"], b["close"]
        if not (day > last and 0 < op < math.inf and 0 < cl < math.inf and target in (0., .25, .5, .75, 1.)):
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

def performance(period, name, signals, bars):
    weights = [1. if name=="hold" else r[name+"_target"] for r in signals]
    m, daily, orders = account(bars,weights)
    stress = account(bars,weights,.0005)[0]
    high = account(bars,weights,.001)[0]
    stats = dict(period=period,strategy=name,days=len(bars),net=m["net_return"],dd=m["max_drawdown"],
                 stress_net=stress["net_return"],stress_dd=stress["max_drawdown"],
                 high_slip_net=high["net_return"],high_slip_dd=high["max_drawdown"],
                 orders=m["order_count"],fees=m["fees"],held=m["held_days"],flat_max=m["longest_flat"],
                 half=m["half_targets"],mean_weight=m["avg_open_weight"])
    return stats,daily,orders


def price_quality(rows,bars):
    vals = lambda k: np.asarray([r[k] for r in rows])
    op,cl = (np.asarray([r[k] for r in bars]) for k in ("open","close"))
    if not np.array_equal(cl[:-1],vals("prev_close")[1:]):
        raise ValueError("昨收与当日收盘不匹配")
    return {**{k:quality(vals("prev_close"),cl,vals(k)) for k in ("close_ret","blend_close")},
            **{k:quality(op[:-1],op[1:],vals(k)[:-1]) for k in ("open_ret","blend_open")}}

def summarize(dest, label, signals, bars, names):
    if len(bars)!=len(signals) or any(a["date"]!=b["date"] for a,b in zip(signals,bars)):
        raise ValueError("行情和预测错位")
    dest.mkdir(parents=True,exist_ok=True)
    daily,stats,orders=[],[],[]
    for i,(s,b) in enumerate(zip(signals,bars)):
        daily.append(dict(**b,predicted_close=s["prev_close"]*(1+s["blend_close"]),
                          predicted_next_open_after_open=b["open"]*(1+s["blend_open"]),
                          next_open=bars[i+1]["open"] if i+1<len(bars) else ""))
    for name in (*names,"hold"):
        m,curve,fills = performance(label,name,signals,bars)
        stats.append(m)
        for item,mark in zip(daily,curve,strict=True):
            for k in ("target","weight","equity","drawdown"):
                item[name+"_"+k]=mark[k]
        orders.extend(dict(strategy=name,**o) for o in fills)
        for y,group in groupby(range(len(bars)),key=lambda j:bars[j]["date"][:4]):
            ix=list(group)
            span=slice(ix[0],ix[-1]+1)
            if len(ix)<len(bars):
                stats.append(performance(y,name,signals[span],bars[span])[0])
    save(dest/"metrics.csv",stats)
    save(dest/"daily.csv",daily)
    save(dest/"orders.csv",orders)
    (dest/"forecast.json").write_text(json.dumps(price_quality(signals,bars),indent=2,allow_nan=False)+"\n",
                                      encoding="utf-8",newline="\n")
    return stats,daily


def paired(daily,base,name):
    def changes(k):
        return np.diff(np.log([CAPITAL]+[v[k+"_equity"] for v in daily]))
    delta=changes(name)-changes(base)
    return dict(mean_log_gain_bp=float(delta.mean()*10000),interval_bp=interval(delta*10000),
                relative_gain=float(np.expm1(delta.sum())),
                relative_ex_best_day=float(np.expm1(delta.sum()-max(delta))),
                relative_ex_best_three=float(np.expm1(delta.sum()-sum(sorted(delta)[-3:]))),
                changed_targets=sum(v[name+"_target"]!=v[base+"_target"] for v in daily))



