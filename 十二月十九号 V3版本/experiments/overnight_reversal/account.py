"""两套独立的计算：逐笔 T+1 账户和按隔夜、日内及成本拆分的对数收益。"""
from __future__ import annotations

from itertools import groupby
from math import isclose, isfinite

import numpy as np

from market_data import LongOnlyT1Account
from settings import TRADING

FEE = TRADING.fee_rate
CAPITAL = TRADING.capital


def validate(target, n, fee, slip):
    raw = np.asarray(target)
    if (n < 1 or raw.shape != (n,) or not np.isin(raw, (0, 1)).all()
            or not 0 <= fee < 1 or not 0 <= slip < 1):
        raise ValueError("需要完整、有限的 0/1 仓位和有效的成交成本")
    return raw.astype(bool)


def performance(rows, target, fee=FEE, slip=0.):
    """只在仓位切换时下单。最后一天不能新买，仍持仓时按收盘清算。"""
    pos = validate(target, len(rows), fee, slip)
    opening = np.array([r["open"] for r in rows], float)
    close = np.array([r["close"] for r in rows], float)
    old = np.r_[False, pos[:-1]]
    pos[-1] &= old[-1]
    buy, sell = pos & ~old, ~pos & old
    sells = sell.astype(int)
    sells[-1] += int(pos[-1])
    r = (old * np.log(opening / np.roll(close, 1)) + pos * np.log(close / opening)
         - buy * (np.log1p(fee) + np.log1p(slip))
         + sells * (np.log1p(-fee) + np.log1p(-slip)))
    equity = CAPITAL * np.exp(np.cumsum(r))
    drawdown = 1 - equity / np.maximum.accumulate(np.maximum(CAPITAL, equity))
    flat = max((sum(1 for _ in g) for f, g in groupby(pos) if not f), default=0)
    daily = np.expm1(r)
    vol = np.std(daily, ddof=1) if len(rows) > 1 else 0.
    summary = {
        "first_day": str(rows[0]["date"]), "last_day": str(rows[-1]["date"]),
        "days": len(rows), "net_return": float(equity[-1] / CAPITAL - 1),
        "final_equity": float(equity[-1]), "max_drawdown": float(drawdown.max()),
        "sharpe_rf_zero": (float(daily.mean() * np.sqrt(252) / vol) if vol > 1e-12 else 0.),
        "roundtrips": int(buy.sum()), "exposure": float(pos.mean()),
        "flat_sessions": int(sum(~pos)), "longest_flat": flat, "fee": fee, "slippage": slip,
    }
    return summary, equity, r, pos


def check_clocks(row, signal, previous):
    day = str(row["date"])
    asof = signal["china_close_date"]
    if (signal["target_date"] != day or not asof < day
            or (previous is not None and asof != str(previous))
            or signal["decision_bjt"] != day + " 09:00"
            or not signal["us_session"] or signal["us_session"] >= day
            or not signal["max_label_date"] <= signal["ridge_fit"] <= asof
            or max(signal["tcn_fit"], signal["utility_fit"]) > asof):
        raise ValueError(f"交易日期或可用信息越界：{day}")


def ledger(rows, signals, target, fee=FEE, slip=0.):
    """按中国开盘前已定的全仓/空仓目标走原项目的分批次持仓账户。"""
    weights = validate(target, len(rows), fee, slip)
    account = LongOnlyT1Account(CAPITAL, [r["date"] for r in rows], fee)
    marks, trades, roundtrips = [], [], []
    peak = last_equity = CAPITAL
    last_date = None

    def fill(row, signal, buy, terminal=False):
        day = row["date"]
        quote = row["close"] if terminal else row["open"]
        price = quote * (1 + slip if buy else 1 - slip)
        before = account.cash
        if buy:
            quantity = before / (price * (1 + fee))
            account.buy(day, price, quantity)
        else:
            quantity = account.units
            account.sell(day, price, quantity)
        charge = price * quantity * fee
        trades.append({
            "date": str(day), "time": "15:00" if terminal else "09:30",
            "side": "BUY" if buy else "SELL", "units": quantity, "quote": quote,
            "price": price, "fee": charge, "cash_after": account.cash,
            "signal_bjt": "PRECOMMITTED_END" if terminal else signal["decision_bjt"],
        })
        if not buy:
            entry = trades[-2]
            if not (entry["side"] == "BUY" and entry["date"] < str(day)
                    and isclose(entry["units"], quantity, abs_tol=1e-8)):
                raise ValueError("持仓与 T+1 卖出记录不符")
            cost = entry["units"] * entry["price"] + entry["fee"]
            sale = quantity * price - charge
            roundtrips.append({
                "entry_date": entry["date"], "exit_date": str(day), "exit_time": trades[-1]["time"],
                "spent": cost, "proceeds": sale, "net_pnl": sale - cost,
                "net_return": sale / cost - 1, "fees": entry["fee"] + charge,
            })

    for i, (row, signal, desired) in enumerate(zip(rows, signals, weights, strict=True)):
        check_clocks(row, signal, last_date)
        final = i == len(rows) - 1
        if desired and not account.units and not final:
            fill(row, signal, True)
        elif not desired and account.units:
            fill(row, signal, False)
        opened = bool(account.units)
        if final and opened:
            fill(row, signal, False, terminal=True)
        value = account.cash + row["close"] * account.units
        if not isfinite(value) or value <= 0 or account.cash < -1e-7 or account.units < 0:
            raise ValueError("账户无效")
        peak = max(peak, value)
        marks.append({
            "date": str(row["date"]), "open": row["open"], "close": row["close"],
            "target": int(desired), "held_after_open": int(opened),
            "cash": account.cash, "units": account.units, "equity": value,
            "daily_return": value / last_equity - 1, "drawdown": 1 - value / peak,
        })
        last_equity, last_date = value, row["date"]
    summary, expected, returns, position = performance(rows, target, fee, slip)
    if (account.units or not np.allclose(expected, [r["equity"] for r in marks], rtol=1e-10, atol=1e-7)
            or not np.array_equal(position, [r["held_after_open"] for r in marks])
            or len(trades) != 2 * summary["roundtrips"]
            or not isclose(np.prod([1 + t["net_return"] for t in roundtrips]),
                           last_equity / CAPITAL, rel_tol=1e-10)):
        raise ValueError("逐笔账户与独立对数收益核对失败")
    summary.update(orders=len(trades), fees_paid=sum(t["fee"] for t in trades),
                   profitable_roundtrips=sum(t["net_pnl"] > 0 for t in roundtrips))
    return summary, marks, trades, roundtrips
