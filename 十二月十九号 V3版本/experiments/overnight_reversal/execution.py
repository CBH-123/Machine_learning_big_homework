"""固定信号的成交敏感性。这里的指数分钟价和 ETF 价格不参与训练或选参。"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path

from market_data import LongOnlyT1Account
from settings import MARKET
from . import account, market, snapshot

FILE = "execution_prices.csv"
META = "execution_sources.json"
SINA = ("https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/"
        "CN_MarketData.getKLineData?symbol=sz{}&scale={}&ma=no&datalen={}")
QQ = ("https://web.ifzq.gtimg.cn/appstock/app/kline/kline?"
      "param=sz{},day,2025-10-10,2026-10-23,320,")
NAMES = ("399006", "159915")


def sina_url(symbol, scale):
    length = 16384 if (symbol, scale) == ("399006", 30) else 5000
    return SINA.format(symbol, scale, length)


def extract(days, daily, bars, reference):
    """腾讯日线交叉检查教师行情与新浪，取新浪首个 30 分钟收盘作为延迟情景。"""
    ordered = [str(r["date"]) for r in days]
    by_day = {str(r["date"]): r for r in days}
    out = {d: {"date": d} for d in ordered}
    checks = {}
    for symbol in NAMES:
        quotes = {q["day"]: q for q in daily[symbol]}
        intraday = {q["day"]: q for q in bars[symbol]}
        verify = {q[0]: [float(v) for v in q[1:5]] for q in
                  reference[symbol]["data"]["sz" + symbol]["day"]}
        if len(quotes) != len(daily[symbol]) or len(intraday) != len(bars[symbol]):
            raise ValueError(f"{symbol} 有重复时间戳")
        diff, gap = [], []
        for d in ordered:
            o, c, h, lo = (float(quotes[d][k]) for k in ("open", "close", "high", "low"))
            first, last = intraday[d + " 10:00:00"], intraday[d + " 15:00:00"]
            delayed = float(first["close"])
            gap.append(max(abs(float(first["open"]) - o), abs(float(last["close"]) - c)))
            diff.append(max(abs(v - w) for v, w in zip((o, c, h, lo), verify[d], strict=True)))
            if not 0 < lo - .0011 <= min(o, c, delayed) <= max(o, c, delayed) <= h + .0011:
                raise ValueError(f"{symbol} 的日内价越界 {d}")
            if symbol == "399006":
                if verify[d] != [by_day[d][k] for k in ("open", "close", "high", "low")]:
                    raise ValueError(f"{d} 教师行情与腾讯日线不符")
            else:
                out[d].update(etf_open=o, etf_close=c)
            out[d][f"at_1000_{symbol}"] = delayed
        if max(diff) > (.0051 if symbol == "399006" else 0.) or max(gap) > .0011:
            raise ValueError(f"{symbol} 多源交叉检查不通过")
        checks[symbol] = dict(rows=len(ordered), max_sina_vs_qq_ohlc=round(max(diff), 6),
                              max_bar_vs_daily_open_close=round(max(gap), 6))
    return list(out.values()), checks


def save(folder, daily, bars, reference):
    if any((folder / k).exists() for k in (FILE, META)):
        raise FileExistsError("采集请使用新目录")
    days = [r for r in market.prices() if r["date"] >= MARKET.start]
    data, checks = extract(days, daily, bars, reference)
    market.write_csv(folder / FILE, data)
    market.write_json(folder / META, {
        "collected": datetime.now(timezone.utc).date().isoformat(),
        "period": [data[0]["date"], data[-1]["date"]],
        "purpose": "fixed-weight execution diagnostics only",
        "sources": {s: [sina_url(s, 240), sina_url(s, 30), QQ.format(s)] for s in NAMES},
        "comparisons": checks, "sha256_lf": market.digest(folder / FILE),
    })


def lot_replay(prices, target, slip=0., lot=100):
    """假设只能买入整百份，余款留在账户，按当日收盘估值。"""
    pos = account.validate(target, len(prices), account.FEE, slip)
    wallet = LongOnlyT1Account(account.CAPITAL, [r["date"] for r in prices], account.FEE)
    peak = account.CAPITAL
    worst = count = 0
    for j, (row, desired) in enumerate(zip(prices, pos, strict=True)):
        last = j == len(pos) - 1
        day = row["date"]
        if desired and not wallet.units and not last:
            px = row["open"] * (1 + slip)
            units = math.floor(wallet.cash / (px * (1 + account.FEE) * lot)) * lot
            if units:
                wallet.buy(day, px, units)
                count += 1
        elif not desired and wallet.units:
            wallet.sell(day, row["open"] * (1 - slip), wallet.units)
        if last and wallet.units:
            wallet.sell(day, row["close"] * (1 - slip), wallet.units)
        value = wallet.cash + wallet.units * row["close"]
        peak = max(peak, value)
        worst = max(worst, 1 - value / peak)
    return dict(net_return=wallet.cash / account.CAPITAL - 1, final_equity=wallet.cash,
                max_drawdown=worst, roundtrips=count)


def scenarios(rows, flags, names):
    meta = json.loads((market.DATA / META).read_text(encoding="utf-8"))
    if meta["sha256_lf"] != market.digest(market.DATA / FILE):
        raise ValueError("成交对照行情校验失败")
    extra = market.read_csv(market.DATA / FILE)
    if [str(r["date"]) for r in rows] != [q["date"] for q in extra]:
        raise ValueError("成交对照日历与考核期不符")
    result = []
    for symbol in NAMES:
        for timing in ("09:30", "10:00"):
            prices = []
            for r, q in zip(rows, extra, strict=True):
                opening = r["open"] if symbol == "399006" else float(q["etf_open"])
                quote = opening if timing == "09:30" else float(q["at_1000_" + symbol])
                close = r["close"] if symbol == "399006" else float(q["etf_close"])
                prices.append(dict(date=r["date"], open=quote, close=close))
            for name in names:
                for slip in (0., .001):
                    for lot in ((0, 100) if symbol == "159915" else (0,)):
                        m = (lot_replay(prices, flags[name], slip, lot) if lot else
                             account.performance(prices, flags[name], slip=slip)[0])
                        result.append(dict(symbol=symbol, execution=timing, strategy=name,
                                           lot=lot, fee=account.FEE, slippage=slip,
                                           **{k: m[k] for k in ("net_return", "final_equity",
                                                               "max_drawdown", "roundtrips")}))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="重新获取成交对照。分时源有滚动长度限制。")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    save(args.out, {s: snapshot.fetch(sina_url(s, 240)) for s in NAMES},
         {s: snapshot.fetch(sina_url(s, 30)) for s in NAMES},
         {s: snapshot.fetch(QQ.format(s)) for s in NAMES})
