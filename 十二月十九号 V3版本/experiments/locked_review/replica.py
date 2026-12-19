"""从四份原始日线分区复算冻结方案。除启动时校验冻结文件外，不读取任何模型、预测或交易存档。

独立实现不导入原项目交易、指标或训练模块。输入为分开的 history 和 exam 两个目录。
交易日顺序由行情读取器控制，买卖指令写入后才向账户交付当天境内价格。
"""
import argparse
import csv
from datetime import datetime
from decimal import Decimal, getcontext
from hashlib import sha256
import json
import math
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

FIRST = "2025-10-10"
LAST = "2026-10-23"
N, STEP = 1260, 20
IDENTIFIER = "dc35ec68cfbe267abb0f4a9af2cc3f71dfece99d8fbb5a63c6e4c23804fde27a"
SYMBOLS = ("GSPC", "IXIC", "DJI", "SPY", "ASHR", "CNXT", "VIX", "KWEB")
FUNDS = (("sz159915", "sz399006"), ("sh510300", "sh000300"),
         ("sh510500", "sh000905"), ("sh510050", "sh000016"))
SHOCK = ("YINN", "BABA", "FXI")
UTILITY = [0, 2, 4, 11, 14, 15, 22, 24]
GATE = [0, 2, 4, 10, 11, 14, 15, 16, 17, 18, 22, 24]
CN = ZoneInfo("Asia/Shanghai")
NY = ZoneInfo("America/New_York")


def assumed_bjt(us_date):
    """仅作模型时钟压力检查。假设美东当日 18:00 才拿到行情，非供应商实测发布时间。"""
    end = datetime.fromisoformat(us_date+" 18:00").replace(tzinfo=NY)
    return end.astimezone(CN).strftime("%Y-%m-%d %H:%M")


def validate_clock(day, cn, us, answer):
    if not (answer <= cn < day and us < day and assumed_bjt(us) < day+" 09:00"):
        raise ValueError(f"{day} 时间越界，国内 {cn}，美国 {us}，最新回答 {answer}")


def targets(op, cl):
    if len(op) != len(cl) or len(op) < N+1:
        raise ValueError("训练数据不足")
    return cl[-N:]/cl[-N-1:-1]-1, op[-N:]/op[-N-1:-1]-1


def pre_entry_risk(op):
    known = np.diff(np.log(op[-N-22:-2]))
    return np.maximum(np.std(np.lib.stride_tricks.sliding_window_view(known, 20), axis=1), .01)


def training_log(batch, next_day, calendar, us_sessions):
    if len(calendar) != len(us_sessions) or len(calendar) < N+2 or calendar[-1] >= next_day:
        raise ValueError(f"{next_day} 拟合日历未严格截断")
    samples = []
    for label, gap in (("close", 0), ("open", 1)):
        for end in range(len(calendar)-N, len(calendar)):
            j = end-gap
            when, feature, us = calendar[j], calendar[j-1], us_sessions[j]
            validate_clock(when, feature, us, feature)
            if not feature < when <= calendar[end] < next_day:
                raise ValueError(f"样本越界 {when}")
            samples.append(dict(batch=batch, first_forecast=next_day, label=label, decision_session=when,
                                feature_date=feature, us_session=us, label_start=calendar[end-1],
                                label_end=calendar[end], last_observed=calendar[-1]))
    return samples


def signal(s):
    buy, stop = [], []
    if s["ridge"] > .0015 and s["utility"] > .5:
        buy.append("price")
    if s["index"] < -.01:
        buy.append("index")
    if s["sector"] < -1.:
        buy.append("sector")
    if s["rank"] > .75:
        buy.append("rank")
    if s["etf_z"] > 1.5:
        buy.append("etf")
    if s["gate"] <= -.003:
        stop.append("gate")
    if s["volume63"] < -1.5:
        stop.append("volume")
    if s["shock"] > 1.5:
        stop.append("world")
    return int(bool(buy) and not stop), "|".join(buy), "|".join(stop)


def scale_window(x, n=126):
    a = np.asarray(x[-n-1:], float)
    return (a[-1]-a[:-1].mean(axis=0))/np.maximum(np.std(a[:-1], axis=0), 1e-9)


def candle(data):
    o, h, low, c, v, a = np.asarray(data[-61:]).T
    ret = np.diff(c)/c[:-1]
    z = [c[-1]/c[-1-w]-1 for w in (1, 2, 5, 10, 20)]
    z.extend(ret[-k-1] for k in (1, 2, 3))
    z.extend(c[-1]/np.mean(c[-w:])-1 for w in (5, 10, 20, 60))
    z.extend(np.std(ret[-w:], ddof=1) for w in (5, 10, 20))
    z.extend(((c[-1]-o[-1])/o[-1], (h[-1]-low[-1])/c[-1],
              (h[-1]-max(c[-1], o[-1]))/c[-1], (min(c[-1], o[-1])-low[-1])/c[-1],
              v[-1]/np.mean(v[-5:])-1, v[-1]/np.mean(v[-20:])-1, np.log((v[-1]+1)/(v[-2]+1)),
              a[-1]/np.mean(a[-20:])-1, np.log((a[-1]+1)/(a[-2]+1)),
              (c[-1]-min(low[-20:]))/max(1e-12, max(h[-20:])-min(low[-20:]))))
    return np.asarray(z)


class Inputs:
    def __init__(self):
        self.cn, self.days, self.usa = [], [], []
        self.relative, self.volume, self.funds, self.premium = [], [], [], []
        self.us_ret, self.cycle, self.shocks, self.vectors = [], [], [], []
        self.us_previous = None

    def close(self, p, q):
        day = p["date"]
        if day != q["date"] or (self.days and day <= self.days[-1]):
            raise ValueError(f"{day} 境内输入错位")
        o, h, low, c, v, a = (float(p[k]) for k in ("open", "high", "low", "close", "volume", "amount"))
        if not 0 < low <= min(o, c) <= max(o, c) <= h or min(v, a) <= 0:
            raise ValueError(f"{day} 境内价格或成交量无效")
        self.days.append(day)
        self.cn.append([o, h, low, c, v, a])
        self.volume.append(np.log(v/np.mean([r[4] for r in self.cn[-3:]])))
        large = [np.log(float(q[k+"_close"])/float(q[k+"_open"])) for k in ("sh000300", "sh000016", "sh000001")]
        self.relative.append(np.mean(large)-np.log(c/o))
        x, y = [], []
        for fund, ticker in FUNDS:
            for col, arr in (("open", x), ("close", y)):
                value = q[fund+"_"+col]
                if not value and (fund, day) != ("sz159915", "2021-02-08"):
                    raise ValueError(f"{day} 其他缺失报价")
                arr.append(np.log(float(value)/float(q[ticker+"_"+col])) if value else np.nan)
        x, y = np.array(x), np.array(y)
        prev = self.premium[-1] if self.premium else y
        self.premium.append(y)
        self.funds.append(np.stack([y-prev, y-x, x-prev, y-np.mean(self.premium[-20:], axis=0)], axis=1).ravel())

    def before(self, day, us, world):
        if len(self.days) != len(self.vectors) or us["date"] != world["date"] or us["date"] >= day:
            raise ValueError(f"{day} 盘前日历错位")
        if self.days:
            validate_clock(day, self.days[-1], us["date"], self.days[-1])
        self.usa.append(us["date"])
        prev, prew = self.us_previous or (us, world)
        new = us["date"] != prev["date"]
        if us["date"] < prev["date"]:
            raise ValueError("美股输入倒退")

        def body(k):
            return np.log(float(us[k])/float(us[k+"_open"])) if new else 0.

        ret = {k: np.log(float(us[k]))-np.log(float(prev[k])) for k in SYMBOLS}
        self.us_ret.append(ret)
        self.cycle.append(np.mean([body(k) for k in ("XLF", "XLI", "XLY")]))
        moves = []
        for key in SHOCK:
            change = np.log(float(world[key+"_close"]))-np.log(float(prew[key+"_close"]))
            if key == "FXI" and new:
                change -= np.log(float(world[key+"_close"])/float(world[key+"_open"]))
            moves.append(np.clip(change, -.25, .25))
        self.shocks.append(moves)
        self.us_previous = (us, world)
        if len(self.days) < 150:
            self.vectors.append(None)
            return None
        x = candle(self.cn)
        recent = np.array(self.cn[-21:])
        op, cl = recent[:, 0], recent[:, 3]
        gap, within = np.log(op[1:]/cl[:-1]), np.log(cl[1:]/op[1:])
        local = [*x[GATE], gap[-1], gap[-5:].mean(), within[-5:].mean(), gap.mean(), within.mean()]
        global_x = [ret[k] for k in ("SPY", "IXIC", "ASHR", "CNXT", "VIX", "KWEB")]
        global_x += [ret[k]/(np.std([a[k] for a in self.us_ret[-20:]])+1e-6) for k in ("SPY", "IXIC")]
        global_x += [body("SPY"), body("CNXT"), ret["CNXT"]-np.log(cl[-1]/cl[-2]), ret["IXIC"]-ret["SPY"]]
        auxiliary = np.nan_to_num(np.clip(scale_window(self.funds), -3., 3.), nan=0.)
        record = dict(x=x, gate=np.array(local+global_x), etf=auxiliary,
                      rank=(sum(v < self.relative[-1] for v in self.relative[-127:-1])+.5)/127.,
                      style=scale_window(self.relative), volume63=scale_window(self.volume, 63),
                      volume126=scale_window(self.volume), index=np.mean([ret[k] for k in ("GSPC", "IXIC", "DJI")]),
                      sector=self.cycle[-1]/np.std(self.cycle[-127:-1]), shock=max(scale_window(self.shocks)))
        if not all(np.isfinite(val).all() for val in record.values()):
            raise ValueError(f"缺失输入 {day}")
        self.vectors.append(record)
        return record


def linear(x, y, penalty, normalize=True):
    if normalize:
        center, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-6)
        z = np.clip((x-center)/scale, -4, 4)
    else:
        z = x
    zx = z-z.mean(axis=0)
    coefficients = np.linalg.solve(zx.T@zx + penalty*np.eye(x.shape[1]), zx.T@(y-y.mean(axis=0)))
    intercept = y.mean(axis=0)-z.mean(axis=0)@coefficients

    def predict(row):
        a = np.clip((row-center)/scale, -4, 4) if normalize else row
        return a@coefficients+intercept
    return predict


def utility(x, y):
    x = x[:, UTILITY]
    center, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-8)
    features = np.column_stack((np.ones(len(x)), np.clip((x-center)/scale, -5, 5)))
    cost = math.atanh(.0005)

    def evaluate(beta):
        fraction = expit(features@beta)
        trade = np.diff(np.r_[0., fraction, 0.])
        magnitude = np.hypot(trade, .02)
        objective = (-np.log1p(fraction*y).sum()+cost*(magnitude-.02).sum())/len(y)
        gradient = -y/(1+fraction*y) - cost*np.diff(trade/magnitude)
        grad = features.T@(gradient*fraction*(1-fraction))/len(y)
        return objective+.00005*(beta@beta), grad+.0001*beta

    result = minimize(evaluate, np.zeros(features.shape[1]), jac=True, method="L-BFGS-B",
                      options={"ftol": 1e-11, "gtol": 1e-8, "maxiter": 100})
    if not result.success:
        raise ValueError("独立持仓模型未收敛")
    return lambda row: float(expit(np.r_[1., np.clip((row[UTILITY]-center)/scale, -5, 5)]@result.x))


class Fitted:
    def __init__(self, price, willingness, risk, spread):
        self.price, self.willingness, self.risk, self.spread = price, willingness, risk, spread

    def forecast(self, r):
        guard = self.risk(r["gate"])
        return dict(ridge=float(self.price(r["x"])), utility=self.willingness(r["x"]),
                    gate=float(np.mean(guard)), etf=float(np.mean(self.spread(r["etf"]))),
                    gate_log_return=float(guard[0]), gate_direction=float(guard[1]))


def fit(past, t):
    if len(past.cn) != t:
        raise ValueError("拟合不能接收当日未公布行情")
    bars = np.asarray(past.cn)
    op, cl = bars[:, 0], bars[:, 3]
    y, opening = targets(op, cl)
    log_open = np.diff(np.log(op[-N-1:]))
    xx = np.stack([v["x"] for v in past.vectors[t-N:t]])
    stock = past.vectors[t-N-1:t-1]
    gate_x, flow_x, util_x = (np.stack([v[k] for v in stock]) for k in ("gate", "etf", "x"))
    risk_y = np.column_stack((log_open.clip(-.05, .05), np.sign(log_open)*.016))
    norm = log_open/pre_entry_risk(op)
    flow_y = np.column_stack((norm.clip(-2., 2.), np.sign(log_open)))
    return Fitted(linear(xx, y.clip(-.05, .05), N), utility(util_x, opening),
                  linear(gate_x, risk_y, N), linear(flow_x, flow_y-flow_y.mean(axis=0), 4*N, False))


class Ledger:
    """使用十进制另记一套账户。先承接旧仓隔夜盈亏，开盘成交后再计当日日内盈亏。"""
    def __init__(self):
        self.cash = self.peak = self.equity = Decimal(100000)
        self.units = Decimal(0)
        self.orders = []
        self.last = ""

    def post(self, day, want, opening, close):
        if not self.last < day <= LAST or want not in (0, 1) or min(opening, close) <= 0:
            raise ValueError("账本日期、委托或报价错误")
        self.last = day
        op, cl = Decimal(str(opening)), Decimal(str(close))
        rate = Decimal(".0005")
        before = self.cash + self.units*op
        fees = Decimal(0)
        action = "持有" if self.units else "空仓"
        if want and not self.units and day != LAST:
            self.units = self.cash/(op*(1+rate))
            fees = self.units*op*rate
            self.cash = Decimal(0)
            action = "买入"
            self.orders.append(dict(day=day, side="BUY", time="09:30", price=op, units=self.units, fee=fees))
        elif self.units and (not want or day == LAST):
            terminal = day == LAST and want
            px = cl if terminal else op
            if not self.orders[-1]["day"] < day:
                raise ValueError("违反隔日卖出")
            fees = px*self.units*rate
            self.cash += px*self.units-fees
            self.orders.append(dict(day=day, side="SELL", time="15:00" if terminal else "09:30",
                                    price=px, units=self.units, fee=fees))
            self.units = Decimal(0)
            action = "期末清仓" if terminal else "卖出"
        after = self.cash+self.units*cl
        self.peak = max(self.peak, after)
        result = dict(date=day, target=want, action=action, open=float(op), close=float(cl),
                      cash=float(self.cash), units=float(self.units), fee=float(fees),
                      overnight=float(before-self.equity), intraday=float(after-before+fees),
                      equity=float(after), drawdown=float(1-after/self.peak))
        self.equity = after
        return result


class Tape:
    """只提前取下一行的年月日。盘前不能用境内价格。"""
    def __init__(self, stream, prior=None):
        self.stream = stream
        self.cols = next(csv.reader([stream.readline()]))
        self.day = stream.read(10)
        self.last = prior

    def take(self):
        if not self.day or (self.last and self.day <= self.last["date"]):
            raise ValueError("行情缺失或日期没有前进")
        row = next(csv.reader([self.day+self.stream.readline()]))
        self.last = dict(zip(self.cols, row, strict=True))
        self.day = self.stream.read(10)
        return self.last

    def before(self, day):
        while self.day and self.day < day:
            self.take()
        if self.last is None or self.last["date"] >= day:
            raise ValueError("不能使用今天的美股日线")
        return self.last


def save(file, rows):
    with file.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def digest(file):
    return sha256(file.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def run(data, freeze, output):
    from contextlib import ExitStack
    getcontext().prec = 45
    if digest(freeze) != IDENTIFIER:
        raise ValueError("此脚本仅核对已经封存的指定版本")
    table = json.loads(freeze.read_text(encoding="utf8"))
    history = data/"history"
    if any(digest(history/k) != v for k, v in table["history"].items()):
        raise ValueError("历史来源错误")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    output.mkdir(exist_ok=True, parents=True)
    with (history/"china.csv").open(encoding="utf-8-sig") as f:
        calendar = [r["date"] for r in csv.DictReader(f)]
    # 只在历史中定位过去 126 个已生成的价差预测，逐个重新训练得到标准化所需的起点。
    anchor = next(i for i, date in enumerate(calendar) if date >= "2023")
    start = anchor+((len(calendar)-126-anchor)//STEP)*STEP
    account, past = Ledger(), Inputs()
    memory, samples, book, fit_days = [], [], [], []
    last_us, last_world, events = None, None, 0
    with (output/"decisions.csv").open("x", encoding="utf-8-sig", newline="") as f, threadpool_limits(1):
        writer = None
        for stage in ("history", "exam"):
            live = stage == "exam"
            with ExitStack() as stack:
                def new_feed(name, previous=None):
                    source = stack.enter_context((data/stage/(name+".csv")).open(encoding="utf-8-sig", newline=""))
                    return Tape(source, previous)

                teacher, cn = new_feed("index"), new_feed("china")
                us, world = new_feed("us", last_us), new_feed("world", last_world)
                if not live:
                    while teacher.day and teacher.day < cn.day:
                        teacher.take()
                while cn.day:
                    date = cn.day
                    if (teacher.day != date or not (date <= LAST if live else date < FIRST)
                            or (live and not events and date != FIRST)):
                        raise ValueError("行情跨分区或日期不一致")
                    n = len(past.cn)
                    today = past.before(date, us.before(date), world.before(date))
                    if live or n >= start:
                        if (events if live else n-start) % STEP == 0:
                            fitted = fit(past, n)
                            if live:
                                cutoff = past.days[-1]
                                fit_days.append(cutoff)
                                samples.extend(training_log(len(fit_days), date, past.days, past.usa[:-1]))
                        forecasts = fitted.forecast(today)
                        if live:
                            validate_clock(date, past.days[-1], past.usa[-1], cutoff)
                            if len(memory) < 126:
                                raise ValueError("ETF 历史不足")
                            row = dict(session=events+1, date=date, decision_bjt=date+" 09:00",
                                       last_cn=past.days[-1], us_session=past.usa[-1],
                                       assumed_us_known=assumed_bjt(past.usa[-1]), batch=len(fit_days),
                                       fit_asof=cutoff, prev_close=past.cn[-1][3],
                                       predicted_close=past.cn[-1][3]*(1+forecasts["ridge"]),
                                       **forecasts, etf_z=scale_window([*memory[-126:], forecasts["etf"]]))
                            row.update({k: today[k] for k in ("rank", "index", "sector", "style",
                                                            "volume63", "volume126", "shock")})
                            want, reasons, stop = signal(row)
                            row.update(target=want, buy_reasons=reasons, veto=stop)
                            if writer is None:
                                writer = csv.DictWriter(f, list(row), lineterminator="\n")
                                writer.writeheader()
                            writer.writerow(row)
                            f.flush()
                            events += 1
                        memory.append(forecasts["etf"])
                    # 只有盘前记录已经写入后才放行境内当天的开盘点和收盘点。
                    index = teacher.take()
                    past.close(index, cn.take())
                    if live:
                        book.append(account.post(date, want, float(index["open"]), float(index["close"])))
                if any(q.day for q in (teacher, us, world)):
                    raise ValueError("未处理的分区尾部")
                last_us, last_world = us.last, world.last
    if len(book) != 252 or book[-1]["date"] != LAST or len(fit_days) != 13 or account.units:
        raise ValueError("重建长度或期末余额异常")
    save(output/"samples.csv", samples)
    save(output/"daily.csv", book)
    save(output/"orders.csv", account.orders)
    record = dict(policy=table["code"], frozen=IDENTIFIER, raw={k: digest(data/"exam"/k) for k in table["history"]},
                  decision_count=events, batches=fit_days, mapped_training_examples=len(samples),
                  entries=len(account.orders)//2, fills=len(account.orders), net=float(account.equity/100000-1),
                  max_dd=max(d["drawdown"] for d in book), equity=float(account.equity),
                  paid=float(sum(t["fee"] for t in account.orders)),
                  files={p.name: digest(p) for p in sorted(output.glob("*.csv"))})
    (output/"result.json").write_text(json.dumps(record, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    print(f"Reconstructed {events} predictions, {len(account.orders)} fills, {record['equity']:.2f} CNY, "
          f"return {record['net']:+.2%}, max DD {record['max_dd']:.2%}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data/auxiliary/locked_walk"))
    cli.add_argument("--frozen", type=Path, default=Path("outputs/locked_walk/selection/frozen.json"))
    cli.add_argument("--out", type=Path, default=Path("outputs/locked_review/replica"))
    args = cli.parse_args()
    run(args.data, args.frozen, args.out)
