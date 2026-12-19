"""逐日提供可见行情。先写出当天决定，才从输入流读该日开高低收。"""
from contextlib import ExitStack
import csv
from datetime import date
from pathlib import Path

from threadpoolctl import threadpool_limits

from experiments.overnight_reversal import market
from . import data, development, freeze, inputs, learn


class DailyFile:
    """向前读的行情流。行首只解析日期，价格由 take() 显式释放。"""

    def __init__(self, stream):
        self.stream = stream
        self.fields = next(csv.reader([stream.readline()]))
        if self.fields[0] != "date":
            raise ValueError("行情首列必须是日期")
        self.day = self._read_date()

    def _read_date(self):
        value = self.stream.read(10)
        if value and str(date.fromisoformat(value)) != value:
            raise ValueError("无效的行情日期")
        return value

    def take(self):
        if not self.day:
            raise ValueError("行情流已结束")
        row = dict(zip(self.fields, next(csv.reader([self.day+self.stream.readline()])), strict=True))
        self.day = self._read_date()
        if self.day and self.day <= row["date"]:
            raise ValueError("行情流日期乱序")
        return row

    def before(self, day, past):
        while self.day and self.day < day:
            if self.day <= past[-1]["date"]:
                raise ValueError("境外价格顺序或分区错误")
            past.append(self.take())


def _forecast_memory(folder):
    previous = development.memory()
    historical = market.read_csv(folder / "history_forecasts.csv")[-126:]
    if len(historical) != 126 or historical[-1]["target_date"] != data.CUTOFF:
        raise ValueError("标准化起点无效")
    for item in historical:
        for key, values in previous.items():
            values.append(float(item[key]))
    return previous


def _append(writer, f, item):
    if writer is None:
        writer = csv.DictWriter(f, fieldnames=list(item), lineterminator="\n")
        writer.writeheader()
    writer.writerow(item)
    f.flush()
    return writer


def play(folder, output, workers=4, *, history=data.HISTORY, exam=data.EXAM):
    folder, output = Path(folder), Path(output)
    policy, picks, signature = freeze.verify(folder, history)
    prices, local, us, world = data.history(history)
    past = inputs.historical(prices, local, us)
    memory = _forecast_memory(folder)
    original = len(prices)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("请使用空的考核目录，避免覆盖既有结果")
    output.mkdir(exist_ok=True, parents=True)
    signals, fits = [], []
    writer = None
    # 到此才打开考核分区，模型只接收已知价格列表、历史特征和一个待预测日期。
    with ExitStack() as stack, threadpool_limits(1), learn.workers(workers) as pool:
        def feed(name):
            return DailyFile(stack.enter_context((exam / name).open(encoding="utf-8-sig", newline="")))

        index, cn, usa, global_ = map(feed, data.NAMES)
        f = stack.enter_context((output / "signals.csv").open("x", encoding="utf-8-sig", newline=""))
        if index.day != data.FIRST:
            raise ValueError("考核开始日错误")
        while index.day:
            day = index.day
            j = len(signals)
            if day > data.LAST or day != cn.day:
                raise ValueError("考核行情越界或缺失")
            if j % learn.CLOCK == 0:
                fit = learn.fit(prices, past, pool, models=(policy.model,), paths=policy.flows)
                fits.append(dict(batch=len(fits)+1, first_session=j+1,
                                 first_prediction=day, **fit.trace))
                print(f"第 {j+1:3} 日 | 用到 {fit.asof} | 首个预测 {day}", flush=True)
            usa.before(day, us)
            global_.before(day, world)
            if us[-1]["date"] != world[-1]["date"]:
                raise ValueError("两个美股日历不一致")
            target = date.fromisoformat(day)
            current = inputs.next_input(prices, local, us, target)
            row = development.normalize(fit.predict(current, past), memory)
            row["shock"] = inputs.shock(world, prices, target, picks)
            row.update(policy.decision(row))
            if policy.model.startswith("vote"):
                row["positive_votes"] = sum(row[f"seed_{s}"] > policy.entry for s in learn.SEEDS)
            row.update(session=j+1, batch=len(fits), policy=policy.code, frozen_sha256=signature)
            if not (row["max_label_date"] <= row["china_close_date"] < day
                    and row["us_session"] < day and fit.asof == fits[-1]["fit_asof"]):
                raise ValueError("预测跨越可用信息边界")
            writer = _append(writer, f, row)
            signals.append(row)
            # 当天中国行情只在信号写出以后被揭晓，第二天起可参与计算。
            prices.append(data.parse_price(index.take()))
            local.append(cn.take())
            past.append(current)
        if (cn.day or usa.day or global_.day or len(signals) != 252
                or signals[-1]["target_date"] != data.LAST):
            raise ValueError("考核日历不完整或含多余行情")
    if freeze.verify(folder, history)[2] != signature:
        raise ValueError("考核中途发生变更")
    market.write_csv(output / "fits.csv", fits)
    return prices[original:], signals, fits
